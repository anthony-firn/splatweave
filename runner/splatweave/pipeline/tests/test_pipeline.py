"""CPU checks of the pipeline: geometry, the camera network, files, the prompt, LoRA parsing, the camera fit.

  cd runner && python -m unittest splatweave.pipeline.tests.test_pipeline        (about a minute; no GPU, no weights)
Without torch (or trimesh, diffusers) installed, the tests that need them are skipped.
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from splatweave.pipeline import export, geom, net, text
from splatweave.pipeline.project import Project

TORCH = importlib.util.find_spec('torch') is not None
needs_torch = unittest.skipUnless(TORCH, 'needs torch')


def sphere_points(n=200000, r=1.):
    rng = np.random.default_rng(0)
    p = rng.normal(size=(n, 3))
    return (p / np.linalg.norm(p, axis=1, keepdims=True) * r).astype(np.float32)


class Geometry(unittest.TestCase):
    def test_look_at(self):
        pose = geom.look_at([3., 2., 4.], [0., 0., 0.])
        R = pose[:3, :3]
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-9))
        self.assertAlmostEqual(np.linalg.det(R), 1., places=9)
        self.assertTrue(np.allclose(R[:, 2], -np.array([3., 2., 4.]) / math.sqrt(29)))
        self.assertLess(R[1, 1], 0)  # (picture down is world down for a camera above the horizon)
        u, v, z = geom.project(np.zeros((1, 3)), pose, np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]]))
        self.assertAlmostEqual(float(u[0]), 320.)
        self.assertAlmostEqual(float(v[0]), 240.)
        self.assertAlmostEqual(float(z[0]), math.sqrt(29))

    def test_sphere_view_fills(self):
        pts = sphere_points(20000)
        pose, K = geom.sphere_view(geom.direction(30., 20.), pts, 832, 480)
        u, v, _ = geom.project(pts, pose, K)
        self.assertAlmostEqual((v.max() - v.min()) / 480, geom.FILL, places=2)
        self.assertAlmostEqual((u.max() + u.min()) / 2, 416., delta=1.)
        self.assertAlmostEqual(float(np.linalg.norm(pose[:3, 3])), geom.RADIUS)

    @needs_torch
    def test_renderer_sphere(self):
        R = geom.PointRenderer(sphere_points(400000))
        d = 4.
        pose, f = geom.look_at([0., 0., d], [0., 0., 0.]), 300.
        K = np.array([[f, 0, 160.], [0, f, 120.], [0, 0, 1]])
        a = R.alpha(pose, K, 320, 240).numpy()
        r_px = f / math.sqrt(d * d - 1)  # (the outline of a ball of radius 1 seen from d)
        self.assertAlmostEqual(a.sum() / (math.pi * r_px ** 2), 1., delta=.06)
        depth = R.depth(pose, K, 320, 240)
        self.assertAlmostEqual(float(depth[120, 160]), d - 1, delta=.03)
        self.assertEqual(float(depth[5, 5]), 0.)
        g = geom.depth_picture(depth)
        self.assertGreater(int(g[120, 160, 0]), int(g[120, 160 + int(r_px * .8), 0]))  # (nearer is brighter)

    @unittest.skipUnless(TORCH and importlib.util.find_spec('trimesh'), 'needs torch and trimesh')
    def test_find_root(self):
        import trimesh
        mesh = trimesh.util.concatenate([trimesh.creation.box((2., 1., .8)), trimesh.creation.icosphere(radius=.45).apply_translation([.8, .6, 0.])])
        pts, _ = geom.surfels(mesh, 300000)
        R = geom.PointRenderer(pts)
        pose, K = geom.sphere_view(geom.direction(40., 20.), pts, 416, 240)
        mask = R.alpha(pose, K, 416, 240).numpy() > .5
        overlap, found, _ = geom.find_root(R, mask)
        self.assertGreater(overlap, .93)
        overlap, found, _ = geom.find_root(R, mask, near=geom.direction(46., 14.))
        self.assertLess(geom.angle(found[:3, 3], pose[:3, 3]), 5.)


class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / 'net'
        cls.pts = sphere_points(5000) * np.array([1., .5, .7], np.float32)
        root_pose, root_K = geom.sphere_view(geom.direction(0., 10.), cls.pts, 416, 240)
        cls.rep = net.plan(cls.path, 200, cls.pts, 416, 240, root_pose, root_K)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_plan(self):
        lat = json.loads((self.path / 'lattice.json').read_text())
        nbs = [len(v['nb']) for k, v in lat['views'].items() if k != 'root']
        self.assertEqual(len(nbs), 200)
        self.assertGreaterEqual(min(nbs), 3)
        self.assertAlmostEqual(float(np.mean(nbs)), 6., delta=1.)
        self.assertGreater(self.rep['spacing_deg'], 10.)

    def test_walk_is_smooth(self):
        n = net.Net(self.path, pts=self.pts)
        start = n.names[50]
        path = n.walk([start, n.nb[start][0]], 5, lambda cur, c: 0.)
        for a, b, c in zip(path, path[1:], path[2:]):
            self.assertLessEqual(n.turn(a, b, c), net.TURN + 1e-9)
        for a, b in zip(path, path[1:]):
            self.assertIn(b, n.views[a]['nb'])

    def test_first_clip_grows_from_root(self):
        n = net.Net(self.path, pts=self.pts)
        kind, frames = net.next_clip(n)
        self.assertEqual(kind, 'grow')
        self.assertEqual(frames[0], ('root', True))
        self.assertTrue(all(not g for _, g in frames[1:]))
        self.assertLessEqual(len(frames), net.VIEWS)
        self.assertEqual((len(frames) - 1) * (net.BETWEEN + 1) % 4, 0)

    def test_ring_stays_in_band(self):
        n = net.Net(self.path, pts=self.pts, ring='0,30')
        kind, frames = net.next_clip(n)
        for v, g in frames:
            if not g:
                self.assertTrue(-1 <= geom.az_el(n.P[v])[1] <= 31, (v, geom.az_el(n.P[v])))

    def test_horizon(self):
        n = net.Net(self.path, pts=self.pts)
        low = [v for v in n.names if n.P0[v][1] < net.HORIZON]
        self.assertTrue(low and all(n.below(v) for v in low))


class Files(unittest.TestCase):
    def test_ply_round_trip_and_splat(self):
        rng = np.random.default_rng(1)
        n = 50
        g = dict(means=rng.normal(size=(n, 3)), quats=rng.normal(size=(n, 4)), log_scales=rng.normal(-4, 1, (n, 3)), opacity_logit=rng.normal(size=n),
                 dc=rng.normal(size=(n, 3)), rest=rng.normal(size=(n, 15, 3)))
        with tempfile.TemporaryDirectory() as d:
            ply = Path(d) / 'g.ply'
            export.write_ply(ply, **g)
            head = ply.read_bytes()[:3000].split(b'end_header')[0].decode()
            names = [x.split()[-1] for x in head.splitlines() if x.startswith('property')]
            self.assertEqual(names[:9], ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'])
            self.assertEqual(names[9:54], [f'f_rest_{i}' for i in range(45)])
            self.assertEqual(names[54:], ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])
            p = export.read_ply(ply)
            self.assertTrue(np.allclose(p['f_rest_1'], g['rest'][:, 1, 0], atol=1e-6))   # (red, second coefficient)
            self.assertTrue(np.allclose(p['f_rest_15'], g['rest'][:, 0, 1], atol=1e-6))  # (green, first)
            self.assertTrue(np.allclose(p['rot_0'], g['quats'][:, 0], atol=1e-6))
            export.ply_to_splat(ply, Path(d) / 'g.splat')
            raw = (Path(d) / 'g.splat').read_bytes()
            self.assertEqual(len(raw), 32 * n)
            x, y, z, sx, sy, sz = struct.unpack('<6f', raw[:24])
            first = int(np.argmax(np.exp(g['log_scales']).prod(1) / (1 + np.exp(-g['opacity_logit']))))
            self.assertTrue(np.allclose([x, y, z], g['means'][first], atol=1e-5))
            self.assertTrue(np.allclose([sx, sy, sz], np.exp(g['log_scales'][first]), rtol=1e-5))


class Prompt(unittest.TestCase):
    def test_neutral(self):
        p = text.prompt('a blue ceramic mug')
        self.assertIn('a blue ceramic mug', p)
        for word in ('car', 'vehicle', 'wheel', 'paint', 'tyre', 'tire'):
            self.assertNotIn(word, (text.TEMPLATE + text.STILL + text.NEGATIVE).lower().replace('carry', ''))
        import re
        for f in Path(text.__file__).parent.rglob('*.py'):  # (no object of ours named anywhere in the code)
            if f.name != 'test_pipeline.py':
                self.assertIsNone(re.search(r'\bcars?\b', f.read_text(), re.I), f.name)
        self.assertEqual(text.NEGATIVE, 'motion blur, blur')
        self.assertEqual(text.TEXT_LENGTH, 512)
        self.assertIn('one object', text.prompt(None))


class Projects(unittest.TestCase):
    def test_events_and_state(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            pic = Path(d) / 'p.png'
            Image.new('RGB', (64, 48), (200, 10, 10)).save(pic)
            p = Project(Path(d) / 'proj')
            p.create(pic, 'a red thing', quality='full')
            self.assertEqual(p.settings['width'], 1280)
            self.assertEqual(p.settings['describe'], 'a red thing')
            p.event('weave', 'half way', .5, 120.)
            rows = [json.loads(x) for x in (p.root / 'events.jsonl').read_text().splitlines()]
            self.assertEqual(set(rows[-1]), {'t', 'stage', 'msg', 'progress', 'eta_s'})
            self.assertEqual((rows[-1]['stage'], rows[-1]['progress'], rows[-1]['eta_s']), ('weave', .5, 120.))
            self.assertEqual(p.stage('weave')['progress'], .5)
            p.set(quality='fast')
            self.assertEqual(p.settings['width'], 832)


    def test_picture_formats(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            for i, fmt in enumerate(('PNG', 'JPEG', 'WEBP')):
                pic = Path(d) / f'p{i}'  # (no extension: the format is found from the file itself)
                Image.new('RGB', (32, 24), (10, 200, 10)).save(pic, fmt)
                p = Project(Path(d) / f'ok{i}')
                p.create(pic, None)
                with Image.open(p.input / 'picture.png') as im:
                    self.assertEqual(im.size, (32, 24))
            for i, fmt in enumerate(('TIFF', 'BMP', 'GIF')):
                pic = Path(d) / f'p.{fmt.lower()}'
                Image.new('RGB', (32, 24), (10, 200, 10)).save(pic, fmt)
                with self.assertRaises(SystemExit) as e:
                    Project(Path(d) / f'no{i}').create(pic, 'a thing')
                self.assertIn('PNG, JPEG or WebP', str(e.exception))
                self.assertFalse((Path(d) / f'no{i}').exists())  # (refused before anything is written)
            mpo = Path(d) / 'p.mpo'  # (opens as a JPEG file, holds several pictures)
            Image.new('RGB', (32, 24)).save(mpo, 'MPO', save_all=True, append_images=[Image.new('RGB', (32, 24), (9, 9, 9))])
            with self.assertRaises(SystemExit) as e:
                Project(Path(d) / 'mpo').create(mpo, None)
            self.assertIn('not MPO', str(e.exception))
            self.assertFalse((Path(d) / 'mpo').exists())

    def test_broken_picture_leaves_nothing(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            whole, cut = Path(d) / 'whole.png', Path(d) / 'cut.png'
            Image.frombytes('RGB', (64, 48), random.Random(0).randbytes(64 * 48 * 3)).save(whole)
            cut.write_bytes(whole.read_bytes()[:len(whole.read_bytes()) // 2])
            with self.assertRaises(SystemExit) as e:
                Project(Path(d) / 'proj').create(cut, None)
            self.assertIn('could not be read', str(e.exception))
            self.assertFalse((Path(d) / 'proj').exists())  # (so the name stays free)
            Project(Path(d) / 'proj').create(whole, None)
            self.assertTrue((Path(d) / 'proj' / 'project.json').exists())

    def test_from_text(self):
        with tempfile.TemporaryDirectory() as d:
            p = Project(Path(d) / 'proj')
            p.create(None, '  a  red desk lamp ', shape='none')
            self.assertEqual((p.meta['start'], p.needs_picture, p.settings['shape']), ('text', True, 'none'))
            wanted = text.texts(p.settings['describe'], p.needs_picture)
            self.assertEqual(set(wanted), {'prompt', 'negative', 'still'})
            self.assertIn('a red desk lamp', wanted['still'])
            self.assertEqual(set(text.texts('x')), {'prompt', 'negative'})
            with self.assertRaises(SystemExit):
                Project(Path(d) / 'other').create(None, None)

    @needs_torch
    def test_no_guide_shape(self):
        from PIL import Image

        from splatweave.pipeline import shape, stage_plan, stage_root
        from splatweave.pipeline.weave import Shape, open_net
        with tempfile.TemporaryDirectory() as d:
            p = Project(Path(d) / 'proj')
            p.create(None, 'a ball', shape='none', views=60)
            w, h = p.size
            yy, xx = np.mgrid[:h, :w]
            mask = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (.4 * h) ** 2
            Image.fromarray(np.where(mask[..., None], 90, 205).astype(np.uint8).repeat(3, 2)).save(p.work / 'root.png')
            Image.fromarray(mask.astype(np.uint8) * 255).save(p.work / 'root-mask.png')
            self.assertEqual(shape.build(p)['kind'], 'none')
            s = Shape(p)
            self.assertIsNone(s.R)
            self.assertAlmostEqual(float(np.linalg.norm(s.few, axis=1).max()), geom.SIZE / 2)
            stage_root(p)
            stage_plan(p)
            n = open_net(p, s)
            self.assertTrue(n.fitted['root']['guess'])
            self.assertEqual(len([v for v in n.names if v != 'root']), 60)


@unittest.skipUnless(TORCH and importlib.util.find_spec('diffusers'), 'needs torch and diffusers')
class Lora(unittest.TestCase):
    def test_keys_and_merge(self):
        import torch
        from safetensors.torch import save_file
        from splatweave.pipeline import video
        rank, dim = 4, 8
        down, up = torch.randn(rank, dim), torch.randn(dim, rank)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'l.safetensors'
            save_file({'diffusion_model.blocks.0.self_attn.q.lora_down.weight': down, 'diffusion_model.blocks.0.self_attn.q.lora_up.weight': up,
                       'diffusion_model.blocks.0.self_attn.q.alpha': torch.tensor(2.), 'diffusion_model.blocks.0.self_attn.q.diff_b': torch.ones(dim)}, f)
            parts = video.open_lora(f)
            self.assertIn('blocks.0.attn1.to_q.weight', parts)
            self.assertIn('blocks.0.attn1.to_q.bias', parts)
            w = torch.zeros(dim, dim)
            merged = video.merge_lora(w, parts['blocks.0.attn1.to_q.weight'], .5, 'cpu', {})
            self.assertTrue(torch.allclose(merged, .5 * (2. / rank) * up @ down, atol=1e-5))


@needs_torch
class Fit(unittest.TestCase):
    def test_ssim_and_rotation(self):
        import torch
        from splatweave.pipeline.fit import rotmat, ssim_map
        a = torch.rand(1, 3, 32, 32)
        self.assertAlmostEqual(float(ssim_map(a, a).mean()), 1., places=4)
        self.assertLess(float(ssim_map(a, torch.rand(1, 3, 32, 32)).mean()), .2)
        q = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
        R = rotmat(q)
        self.assertTrue(torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(5, 3, 3), atol=1e-5))
        self.assertTrue(torch.allclose(rotmat(torch.tensor([[1., 0, 0, 0]]))[0], torch.eye(3)))


if __name__ == '__main__':
    unittest.main()
