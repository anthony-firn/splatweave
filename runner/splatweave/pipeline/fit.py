"""The Gaussian fit: the views (never the root picture: it comes from another source and its look would not match)
from their fitted cameras, with gsplat.

  - Loss: the view's object laid on a plain colour (a new random colour every step) against the fit drawn on the same
    colour: L1, plus SSIM (0.2), plus coverage against the view's mask. The backdrop then asks for nothing, and a
    Gaussian gains nothing by turning transparent or by spreading into it.
  - Only the object's box is drawn (one step in eight the whole frame, to catch strays); three views a step.
  - Adam per parameter group; colour with direction (degree 3).
  - Penalties on opacity and on each Gaussian's thinnest axis: Gaussians no view needs fade, and are moved next to
    ones that count (relocation, every 200 steps until 80%).
  - Each view's own exposure (one gain): the video model draws the same object brighter in one clip than another.
  - Each view's camera is corrected (rotation, shift, lens) from half way; when going on from a checkpoint, new views'
    cameras are first lined up on the Gaussians held still.
  - Held-out views (hold N: every view whose number divides by N): their cameras are lined up afterwards and their
    marks are the honest ones (held.jpg).
  - Marks per view: the difference inside the view's mask, where on the view it sits (the neighbour on that side),
    rank (0 like most views, 1 twice the middle difference), sharpness against the view's own. The weave redoes views
    with a high rank first.
Starts on the guide shape (from the first step the Gaussians are free).
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from PIL import Image

from .export import C0, ply_to_splat, write_ply
from .geom import SIZE
from .project import atomic_json
from .shape import ball

U = SIZE / 4.3  # the settings below were tuned on an object 4.3 units long: scaled to ours


def ssim_map(a, b):
    """a, b: 1 x 3 x H x W in 0..1; the standard 11 x 11 Gaussian SSIM map (valid region)"""
    import torch
    import torch.nn.functional as F
    g = torch.exp(-(torch.arange(11, dtype=torch.float32, device=a.device) - 5) ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    mu_a, mu_b = F.conv2d(a, w, groups=3), F.conv2d(b, w, groups=3)
    va, vb = F.conv2d(a * a, w, groups=3) - mu_a ** 2, F.conv2d(b * b, w, groups=3) - mu_b ** 2
    cov = F.conv2d(a * b, w, groups=3) - mu_a * mu_b
    c1, c2 = .01 ** 2, .03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))


def rotmat(q):
    import torch
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def load_views(net, s, hold):
    w, h = net.w // s, net.h // s
    margin = int(24 * net.w / 1280)
    small = lambda x: x if s == 1 else x.reshape(x.shape[0] // s, s, x.shape[1] // s, s, *x.shape[2:]).mean((1, 3))  # noqa: E731
    views = []
    for n in net.names:
        if not net.made(n) or n not in net.fitted or not (net.path / 'mask' / f'{n}.png').exists():
            continue
        f = net.fitted[n]
        file = net.path / 'pool' / f'{n}.png'
        x = np.asarray(Image.open(file).convert('RGB'), np.float32) / 255
        mask = np.asarray(Image.open(net.path / 'mask' / f'{n}.png').convert('L')) > 127
        edge = np.concatenate([x[:6].reshape(-1, 3), x[-6:].reshape(-1, 3), x[:, :6].reshape(-1, 3), x[:, -6:].reshape(-1, 3)])
        ys, xs = np.where(mask)
        if not len(xs):
            continue
        x0, y0 = max(0, (xs.min() - margin) // s * s), max(0, (ys.min() - margin) // s * s)
        x1, y1 = min(w * s, -(-(xs.max() + 1 + margin) // s) * s), min(h * s, -(-(ys.max() + 1 + margin) // s) * s)
        views.append({'name': n, 'pose': np.asarray(f['pose'], np.float64), 'K': np.asarray(f['K'], np.float64), 'bg': np.median(edge, 0),
                      'pic': file.stat().st_mtime_ns, 'box': (int(x0) // s, int(y0) // s, int(x1) // s, int(y1) // s), 'held': bool(hold) and n != 'root' and int(n[1:]) % hold == 0,
                      'img': small(x[y0:y1, x0:x1]).astype(np.float16), 'msk': small(mask[y0:y1, x0:x1].astype(np.float32)).astype(np.float16)})
    return views, w, h


def fit(project, quick=False, hold=None, steps=None):
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from .weave import open_net
    st = project.settings
    net = open_net(project)
    out = project.work / 'fit'
    out.mkdir(exist_ok=True)
    s, hold = st['fit_scale'], st.get('hold', 0) if hold is None else hold
    views, w, h = load_views(net, s, hold)
    held = np.array([v['held'] for v in views])
    if len(views) - held.sum() < 3:
        project.event('fit', f'only {len(views)} views with cameras: nothing to fit yet')
        return None
    ck = out / 'checkpoint.npz'
    old = np.load(ck, allow_pickle=False) if ck.exists() and quick else None
    steps = steps or (st['fit_steps'] // 6 if old is not None else st['fit_steps'])
    dev = torch.device('cuda')
    rng = np.random.default_rng(7)
    t0 = time.time()
    project.event('fit', f"fitting {len(views)} views ({int(held.sum())} held out), {steps} steps" + (' going on from the last fit' if old is not None else ''), 0.)
    keys = ('means', 'quats', 'log_scales', 'opacity', 'colour', 'shade')
    was, again = {}, set()
    if old is not None:
        init = {k: torch.from_numpy(old[k]).to(dev) for k in keys}
        ix = {str(x): j for j, x in enumerate(old['names'])}
        for v in views:
            j = ix.get(v['name'])
            same = j is not None and int(old['pic'][j]) == v['pic'] and np.abs(old['base'][j] - np.linalg.inv(v['pose'])).max() < 1e-6
            if same:
                was[v['name']] = (old['cam'][j], old['tone'][j])
            else:
                again.add(v['name'])
    else:
        z = np.load(project.work / 'shape-points.npz') if (project.work / 'shape-points.npz').exists() else dict(zip(('pts', 'nrm'), ball(st['fit_count'])))
        pick = rng.choice(len(z['pts']), min(st['fit_count'], len(z['pts'])), replace=False)  # (no guide shape: a ball to start from)
        pts, nrm = z['pts'][pick].astype(np.float32), z['nrm'][pick].astype(np.float32)
        cols = np.full((len(views), len(pts), 3), np.nan, np.float32)
        for k, v in enumerate(views):  # (each Gaussian's first colour: the middle of what the views facing it show there)
            if v['held']:
                continue
            x = np.asarray(Image.open(net.path / 'pool' / f"{v['name']}.png").convert('RGB'), np.float32) / 255
            w2c = np.linalg.inv(v['pose']).astype(np.float32)
            c = pts @ w2c[:3, :3].T + w2c[:3, 3]
            u, vv = v['K'][0, 0] * c[:, 0] / c[:, 2] + v['K'][0, 2], v['K'][1, 1] * c[:, 1] / c[:, 2] + v['K'][1, 2]
            eye = v['pose'][:3, 3].astype(np.float32)
            facing = ((eye - pts) * nrm).sum(1) / np.linalg.norm(eye - pts, axis=1) > .35
            ok = (u >= 0) & (u < net.w - 1) & (vv >= 0) & (vv < net.h - 1) & facing
            cols[k, ok] = x[vv[ok].astype(int), u[ok].astype(int)]
        with np.errstate(all='ignore'):
            col0 = np.nanmedian(cols, 0)
        col0[np.isnan(col0)] = .35
        q = np.column_stack([1 + nrm[:, 2], -nrm[:, 1], nrm[:, 0], np.zeros(len(nrm))])  # (flat discs lying in the surface)
        q[np.linalg.norm(q, axis=1) < 1e-6] = [0, 1, 0, 0]
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        init = {'means': torch.from_numpy(pts).to(dev), 'quats': torch.from_numpy(q.astype(np.float32)).to(dev),
                'log_scales': torch.tensor([math.log(.011 * U), math.log(.011 * U), math.log(.003 * U)], device=dev).expand(len(pts), 3).clone(),
                'opacity': torch.full((len(pts),), 2., device=dev), 'colour': torch.from_numpy(((col0 - .5) / C0).astype(np.float32)).to(dev)[:, None, :].contiguous(),
                'shade': torch.zeros(len(pts), 15, 3, device=dev)}
    par = {k: torch.nn.Parameter(v.float().clone()) for k, v in init.items()}
    par['cam'] = torch.nn.Parameter(torch.from_numpy(np.array([was[v['name']][0] if v['name'] in was else np.zeros(7) for v in views], np.float32)).to(dev))
    par['tone'] = torch.nn.Parameter(torch.from_numpy(np.array([was[v['name']][1] if v['name'] in was else np.zeros(1) for v in views], np.float32)).to(dev))
    lr = {'tone': 1e-3, 'means': 2e-4 * U, 'quats': 1e-3, 'log_scales': 5e-3, 'opacity': 3e-2, 'colour': 1.5e-3, 'shade': 1e-4, 'cam': 1e-4}
    opt = torch.optim.Adam([{'params': [par[k]], 'lr': lr[k], 'name': k} for k in par], eps=1e-15)
    cimg = [torch.from_numpy(v['img']).to(dev) for v in views]
    cmsk = [torch.from_numpy(v['msk']).to(dev) for v in views]
    bgs = [torch.from_numpy(v['bg'].astype(np.float32)).to(dev) for v in views]
    vm0 = [torch.from_numpy(np.linalg.inv(v['pose'])).float().to(dev) for v in views]
    Ks, Kc = [], []
    for v in views:
        K = torch.from_numpy(v['K']).float().to(dev).clone()
        K[:2] /= s
        Ks.append(K)
        K = K.clone()
        K[0, 2] -= v['box'][0]
        K[1, 2] -= v['box'][1]
        Kc.append(K)

    def whole(i, fill=None):  # a view's picture and mask as the whole frame (outside the box: its backdrop, no object)
        x0, y0, x1, y1 = views[i]['box']
        m = F.pad(cmsk[i].float(), (x0, w - x1, y0, h - y1))
        p = (bgs[i] if fill is None else fill).expand(h, w, 3).clone()
        p[y0:y1, x0:x1] = cimg[i].float()
        return p, m

    def tint(o, al, bg, t):  # the view's exposure: one gain, at most a third up or down, on the object only
        c = o if bg is None else o - bg * (1 - al)[..., None]
        c = c * t.clamp(-.3, .3).exp()
        return c if bg is None else c + bg * (1 - al)[..., None]

    def viewmat(i, xi=None):
        xi = par['cam'][i] if xi is None else xi
        zero = torch.zeros((), device=dev)
        S = torch.stack([torch.stack([zero, -xi[2], xi[1]]), torch.stack([xi[2], zero, -xi[0]]), torch.stack([-xi[1], xi[0], zero])])
        M = torch.cat([torch.cat([torch.matrix_exp(S), xi[3:6, None]], 1), torch.tensor([[0, 0, 0, 1.]], device=dev)], 0)
        e, one = xi[6].exp(), torch.ones((), device=dev)
        return torch.diag(torch.stack([e, e, one, one])) @ M @ vm0[i]  # (the lens through the view matrix: gsplat gives Ks no gradient)

    def draw(vms, Kl, ww, hh, bg, frozen=False):
        p = {k: (par[k].detach() if frozen else par[k]) for k in keys}
        return rasterization(means=p['means'], quats=p['quats'], scales=p['log_scales'].exp(), opacities=p['opacity'].sigmoid(), colors=torch.cat([p['colour'], p['shade']], 1),
                             sh_degree=3, viewmats=vms, Ks=Kl, width=ww, height=hh, near_plane=.01, far_plane=100., packed=False, rasterize_mode='antialiased', backgrounds=bg)[:2]

    def lineup(i, n_steps, patience=None):
        """the view's camera (and exposure) moved until the Gaussians, held still, lie on it"""
        grey = torch.full((3,), .5, device=dev)
        p, m = whole(i, grey)
        tgt = p * m[..., None] + grey * (1 - m)[..., None]
        xi = torch.cat([par['cam'].detach()[i], par['tone'].detach()[i] / 3]).clone().requires_grad_(True)
        o_ = torch.optim.Adam([xi], lr=2e-3)
        best, gain = (1e9, xi.detach().clone()), 0
        for t in range(n_steps):
            for g in o_.param_groups:
                g['lr'] = 2e-3 * (.05 ** (t / n_steps))
            o, al = draw(viewmat(i, xi)[None], Ks[i][None], w, h, grey[None], frozen=True)
            loss = (tint(o[0], al[0, ..., 0], grey, xi[7:] * 3) - tgt).abs().mean() + (al[0, ..., 0] - m).abs().mean()
            if float(loss) < best[0]:
                gain = t if float(loss) < .995 * best[0] else gain
                best = (float(loss), xi.detach().clone())
            if patience and t - gain > patience:
                break
            o_.zero_grad(set_to_none=True)
            loss.backward()
            o_.step()
        with torch.no_grad():
            par['cam'][i], par['tone'][i] = best[1][:7], best[1][7:] * 3

    for i, v in enumerate(views):
        if old is not None and v['name'] in again and not v['held']:
            lineup(i, 300, patience=40)
    often = np.where([v['name'] in again for v in views], 4., 1.) * ~held  # (new views are trained on more often)
    often = often / often.sum()
    seen = torch.from_numpy(~held).to(dev)
    res = .3 if old is not None else 1.  # (going on: rates start lower, so the fit is not shaken loose)

    def rate(k, step, end):
        f = res * ((end / res) ** (step / steps)) if res > end else end
        return lr[k] * f * (min(1., (step + 1) / 200) if res < 1 else 1.)
    top = math.log(.035 * U)
    OPREG, FLAT = .01, 100. / U
    log, run_ = [], []
    t_train = time.time()
    for step in range(steps):
        batch = [int(x) for x in rng.choice(len(views), min(3, int((~held).sum())), replace=False, p=often)]
        for g in opt.param_groups:
            if g['name'] == 'means':
                g['lr'] = rate('means', step, .02)
            elif g['name'] in ('colour', 'opacity', 'log_scales', 'quats'):
                g['lr'] = rate(g['name'], step, .1)
            elif g['name'] == 'cam':
                g['lr'] = 0. if (old is None and step < .5 * steps) else lr['cam']
        loss = (.01 / U) * par['log_scales'].exp().amax(1).mean() + FLAT * par['log_scales'].exp().amin(1).mean() + OPREG * par['opacity'].sigmoid().mean()
        full = step % 8 == 7
        size = [(h, w) if full else tuple(cimg[i].shape[:2]) for i in batch]
        bgc = torch.rand(len(batch), 3, device=dev)
        o_, al_ = draw(torch.stack([viewmat(i) for i in batch]), torch.stack([(Ks if full else Kc)[i] for i in batch]), max(x[1] for x in size), max(x[0] for x in size), bgc)
        for j, i in enumerate(batch):
            bg, (hj, wj) = bgc[j], size[j]
            o, al = o_[j, :hj, :wj], al_[j, :hj, :wj, 0]
            o = tint(o, al, bg, par['tone'][i])
            p, m = whole(i, bg) if full else (cimg[i].float(), cmsk[i].float())
            tgt = p * m[..., None] + bg * (1 - m)[..., None]
            li = .8 * (o - tgt).abs().mean() + .2 * (al - m).abs().mean() + .2 * (1 - ssim_map(o.clamp(0, 1).permute(2, 0, 1)[None], tgt.permute(2, 0, 1)[None]).mean())
            loss = loss + li * (hj * wj / (w * h)) / len(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run_.append(float(loss))
        with torch.no_grad():
            par['tone'][seen] -= par['tone'][seen].mean(0)  # (exposures are differences between views; the object keeps the middle one)
            par['log_scales'].clamp_(max=top)
            if step % 200 == 199 and step < .8 * steps:  # Gaussians that came to nothing start again beside ones that count
                op = par['opacity'].sigmoid()
                dead = torch.where(op < .02)[0]
                if len(dead):
                    src = torch.multinomial(op, len(dead), replacement=True)
                    for k in ('quats', 'colour', 'shade'):
                        par[k][dead] = par[k][src]
                    par['log_scales'][src] -= .2
                    par['log_scales'][dead] = par['log_scales'][src]
                    par['means'][dead] = par['means'][src] + (rotmat(par['quats'][src]) @ (torch.randn(len(dead), 3, device=dev) * par['log_scales'][src].exp())[..., None])[..., 0]
                    par['opacity'][dead] = par['opacity'][src].clamp(max=0.)
                    for k in keys:
                        for key in ('exp_avg', 'exp_avg_sq'):
                            if key in opt.state.get(par[k], {}):
                                opt.state[par[k]][key][dead] = 0
        if step % 250 == 249:
            log.append(round(float(np.mean(run_[-250:])), 4))
            el = time.time() - t_train
            project.event('fit', f'step {step + 1} of {steps}: loss {log[-1]}', (step + 1) / steps, el / (step + 1) * (steps - step - 1))
    for i in np.flatnonzero(held):  # a held-out view's camera alone is lined up on the finished fit
        lineup(int(i), 150)
    marks, rows = {}, []
    now = time.time()
    with torch.no_grad():
        for i, v in enumerate(views):
            o, al = draw(viewmat(i)[None], Ks[i][None], w, h, bgs[i][None])
            o = tint(o[0], al[0, ..., 0], bgs[i], par['tone'][i])
            im, mk = whole(i)
            d = (o - im).abs().mean(-1)
            obj = (mk > .5).float()
            on = ((mk > .5) | (al[0, ..., 0] > .5)).float()
            err = float((d * obj).sum() / obj.sum().clamp(min=1))
            yy, xx = torch.meshgrid(torch.arange(h, device=dev).float(), torch.arange(w, device=dev).float(), indexing='ij')
            wgt, size = (d * on) ** 2, math.sqrt(float(on.sum()) + 1)
            du = float(((xx * wgt).sum() / wgt.sum().clamp(min=1e-9) - (xx * on).sum() / on.sum().clamp(min=1)) / size)
            dv = float(((yy * wgt).sum() / wgt.sum().clamp(min=1e-9) - (yy * on).sum() / on.sum().clamp(min=1)) / size)
            toward = None
            if math.hypot(du, dv) > .06:  # the difference sits to one side: the neighbour on that side sees it squarely
                t = du * v['pose'][:3, 0] + dv * v['pose'][:3, 1]
                cand = [(float((net.X[m] - net.X[v['name']]) @ t / (np.linalg.norm(net.X[m] - net.X[v['name']]) + 1e-9)), m) for m in net.views[v['name']]['nb']]
                toward = max(cand)[1] if cand else None
            edges = lambda x: (x[1:, 1:] - x[:-1, 1:]).abs().mean(-1) + (x[1:, 1:] - x[1:, :-1]).abs().mean(-1)  # noqa: E731
            sharp = float((edges(o) * obj[1:, 1:]).sum() / (edges(im) * obj[1:, 1:]).sum().clamp(min=1e-9))
            marks[v['name']] = {'difference': round(err, 4), 'side': [round(du, 3), round(dv, 3)], 'toward': toward, 'sharp': round(sharp, 3),
                                'exposure': round(float(par['tone'][i, 0].clamp(-.3, .3).exp()), 3), 'lens': round(float(par['cam'][i, 6].exp()), 3), 'at': now,
                                **({'held': True} if v['held'] else {})}
            rows.append((err, v['name'], (o.clamp(0, 1) * 255).byte().cpu().numpy(), (d * on).cpu().numpy()))
        trained = [m['difference'] for m in marks.values() if not m.get('held')]
        med = float(np.median(trained))
        for m in marks.values():
            m['rank'] = round(float(np.clip(m['difference'] / med - 1, 0, 1)), 3)
        rows.sort(key=lambda r: -r[0])
        pic = lambda x, n=None: Image.fromarray(x if x.dtype == np.uint8 else (np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((w // 2, h // 2))  # noqa: E731
        trio = lambda r: (np.asarray(Image.open(net.path / 'pool' / f'{r[1]}.png').convert('RGB')), r[2], np.repeat((r[3] * 4)[..., None], 3, -1))  # noqa: E731
        for file, chosen in (('sheet.jpg', [r for r in rows if not marks[r[1]].get('held')][:6]), ('held.jpg', sorted([r for r in rows if marks[r[1]].get('held')], key=lambda r: r[1]))):
            if chosen:  # each row: the view | the fit's picture of it | the difference (x4)
                sheet = Image.new('RGB', (w // 2 * 3, h // 2 * len(chosen)), (20, 20, 20))
                for k, r in enumerate(chosen):
                    for j, x in enumerate(trio(r)):
                        sheet.paste(pic(x), (j * (w // 2), k * (h // 2)))
                sheet.save(out / file, quality=90)
        np.savez(ck, names=np.array([v['name'] for v in views]), base=np.stack([np.linalg.inv(v['pose']) for v in views]), pic=np.array([v['pic'] for v in views], np.int64),
                 **{k: par[k].detach().cpu().numpy() for k in par})
        keep = (par['opacity'].sigmoid() > .02).cpu().numpy()
        g = {k: par[k].detach().cpu().numpy()[keep] for k in keys}
    project.out.mkdir(exist_ok=True)
    n = write_ply(project.out / 'gaussians.ply', g['means'], g['quats'], g['log_scales'], g['opacity'], g['colour'][:, 0], g['shade'])
    ply_to_splat(project.out / 'gaussians.ply', project.out / 'gaussians.splat')
    rep = {'views': len(views), 'held': int(held.sum()), 'gaussians': int(n), 'steps': steps, 'fresh': old is None, 'minutes': round((time.time() - t0) / 60, 1),
           'middle_difference': round(med, 4), 'middle_sharp': round(float(np.median([m['sharp'] for m in marks.values() if not m.get('held')])), 3),
           'loss': log, 'worst': [r[1] for r in rows[:6]], 'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2), 'at': now, 'fingerprint': fingerprint(net)}
    if held.any():
        rep['held_difference'] = round(float(np.median([m['difference'] for m in marks.values() if m.get('held')])), 4)
    atomic_json(out / 'marks.json', marks)
    atomic_json(out / 'fit.json', rep)
    project.event('fit', f"{n:,} Gaussians from {len(views)} views in {rep['minutes']} min; middle difference {rep['middle_difference']}", 1., 0.)
    return rep


def fingerprint(net):
    """the views, their pictures and cameras a fit is made from: a new fit is due when this changes"""
    import hashlib
    rows = [(n, (net.path / 'pool' / f'{n}.png').stat().st_mtime_ns, net.fitted[n]['pose']) for n in net.names if net.made(n) and n in net.fitted]
    return hashlib.sha1(json.dumps(rows).encode()).hexdigest()[:16]
