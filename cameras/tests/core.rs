//! Synthetic checks of the pieces: no c5 data.

use splatweave_cameras::ba::{adjust, BaOptions, Obs, Tie};
use splatweave_cameras::geom::Cam;
use splatweave_cameras::gpusift;
use splatweave_cameras::image::{Gray, Mask};
use splatweave_cameras::math::{self, Rng, V3};
use splatweave_cameras::matching::{match_pair, Desc16, MatchOptions};
use splatweave_cameras::pnp;
use splatweave_cameras::sift::{sift, SiftOptions};
use splatweave_cameras::sparse::{analyse, BlockChol};
use splatweave_cameras::twoview;

fn uniform(r: &mut Rng) -> f64 {
    (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}
fn gauss(r: &mut Rng) -> f64 {
    let (a, b) = (uniform(r).max(1e-300), uniform(r));
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn look_at(c: V3, target: V3) -> Cam {
    // camera looking at target, y down (world y up)
    let z = math::unit(math::sub(target, c));
    let x = math::unit(math::cross(z, [0.0, -1.0, 0.0]));
    let y = math::cross(z, x);
    Cam { r: [x, y, z], c, f: 2400.0, pp: [640.0, 360.0] }
}

fn ring(n: usize, radius: f64, height: f64, span_deg: f64) -> Vec<Cam> {
    (0..n)
        .map(|i| {
            let a = (i as f64 / n as f64 * span_deg).to_radians();
            look_at([radius * a.sin(), height, radius * a.cos()], [0.0, 0.6, 0.0])
        })
        .collect()
}

#[test]
fn nearest_rotation_recovers() {
    let r0 = math::rot([0.3, -0.7, 1.1]);
    let r = math::nearest_rotation(&r0);
    assert!(math::angle_deg(&r, &r0) < 1e-6);
    // and the noisy average of rotations
    let mut s = [[0.0; 3]; 3];
    for k in 0..5 {
        let q = math::mm(&math::rot([0.001 * k as f64, 0.0, -0.001]), &r0);
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += q[i][j];
            }
        }
    }
    assert!(math::angle_deg(&math::nearest_rotation(&s), &r0) < 0.5);
}

#[test]
fn svd3_reconstructs() {
    let a = [[1.0, 2.0, 3.0], [-2.0, 0.5, 4.0], [0.3, 0.1, -1.0]];
    let (u, s, v) = math::svd3(&a);
    for i in 0..3 {
        for j in 0..3 {
            let mut x = 0.0;
            for k in 0..3 {
                x += u[i][k] * s[k] * v[j][k];
            }
            assert!((x - a[i][j]).abs() < 1e-9, "{i}{j} {x} {}", a[i][j]);
        }
    }
}

#[test]
fn p3p_and_pnp() {
    let mut rng = Rng::new(7);
    let cam = look_at([2.0, 1.8, 8.5], [0.0, 0.6, 0.0]);
    let pts: Vec<V3> = (0..200).map(|_| [gauss(&mut rng) * 1.0, 0.6 + gauss(&mut rng) * 0.5, gauss(&mut rng) * 2.0]).collect();
    let uv: Vec<[f64; 2]> = pts.iter().map(|p| cam.project(*p).unwrap()).collect();
    let j: Vec<V3> = uv.iter().map(|q| cam.ray_cam(*q)).collect();
    let sols = pnp::p3p(&[pts[0], pts[1], pts[2]], &[j[0], j[1], j[2]]);
    assert!(!sols.is_empty());
    let best = sols
        .iter()
        .map(|(r, t)| {
            let c = math::scale(math::mtv(r, *t), -1.0);
            math::angle_deg(r, &cam.r) + math::norm(math::sub(c, cam.c))
        })
        .fold(f64::INFINITY, f64::min);
    assert!(best < 1e-6, "p3p off by {best}");
    // noisy with 30% outliers
    let mut uvn = uv.clone();
    for (k, q) in uvn.iter_mut().enumerate() {
        if k % 10 < 3 {
            *q = [uniform(&mut rng) * 1280.0, uniform(&mut rng) * 720.0];
        } else {
            q[0] += gauss(&mut rng) * 0.7;
            q[1] += gauss(&mut rng) * 0.7;
        }
    }
    let (est, inl) = pnp::pnp_ransac(&pts, &uvn, cam.f, cam.pp, &pnp::PnpOptions::default(), 3).unwrap();
    let deg = math::angle_deg(&est.r, &cam.r);
    let off = math::norm(math::sub(est.c, cam.c));
    assert!(deg < 0.05 && off < 0.05, "pnp {deg} deg {off} m");
    assert!(inl.iter().filter(|&&v| v).count() >= 130);
}

#[test]
fn sparse_cholesky_matches_dense() {
    let mut rng = Rng::new(3);
    let nodes = 30;
    let dims: Vec<usize> = (0..nodes).map(|i| if i < 25 { 7 } else { 1 }).collect();
    let mut edges = Vec::new();
    for i in 0..nodes {
        for j in i + 1..nodes {
            // a banded part, random links, and the last 12 nodes all linked (the dense tail)
            if (j - i) <= 3 || rng.below(10) == 0 || i >= 18 {
                edges.push((i, j));
            }
        }
    }
    let base: Vec<usize> = dims.iter().scan(0, |a, d| {
        let b = *a;
        *a += d;
        Some(b)
    }).collect();
    let n: usize = dims.iter().sum();
    let mut dense = vec![0.0; n * n];
    let mut sys = BlockChol::new(analyse(nodes, &edges), dims.clone());
    let mut blocks = Vec::new();
    for &(a, b) in &edges {
        let blk: Vec<f64> = (0..dims[a] * dims[b]).map(|_| gauss(&mut rng) * 0.1).collect();
        blocks.push((a, b, blk));
    }
    for i in 0..nodes {
        let mut blk = vec![0.0; dims[i] * dims[i]];
        for d in 0..dims[i] {
            blk[d * dims[i] + d] = 10.0;
        }
        blocks.push((i, i, blk));
    }
    for (a, b, blk) in &blocks {
        sys.add(*a, *b, blk);
        for x in 0..dims[*a] {
            for y in 0..dims[*b] {
                dense[(base[*a] + x) * n + base[*b] + y] += blk[x * dims[*b] + y];
                if a != b {
                    dense[(base[*b] + y) * n + base[*a] + x] += blk[x * dims[*b] + y];
                }
            }
        }
    }
    let rhs: Vec<f64> = (0..n).map(|_| gauss(&mut rng)).collect();
    let want = math::chol_solve(&dense, &rhs, n).unwrap();
    assert!(sys.factor());
    let mut got = rhs.clone();
    sys.solve(&mut got);
    let err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(err < 1e-10, "sparse vs dense {err}");
}

#[test]
fn fundamental_ransac() {
    let mut rng = Rng::new(11);
    let c1 = look_at([0.0, 1.8, 9.0], [0.0, 0.6, 0.0]);
    let c2 = look_at([1.2, 1.9, 8.9], [0.0, 0.6, 0.0]);
    let pts: Vec<V3> = (0..300).map(|_| [gauss(&mut rng), 0.6 + gauss(&mut rng) * 0.5, gauss(&mut rng) * 2.0]).collect();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for (k, p) in pts.iter().enumerate() {
        let a = c1.project(*p).unwrap();
        let mut b = c2.project(*p).unwrap();
        if k % 5 == 0 {
            b = [uniform(&mut rng) * 1280.0, uniform(&mut rng) * 720.0];
        }
        x1.push([a[0] + gauss(&mut rng) * 0.5, a[1] + gauss(&mut rng) * 0.5]);
        x2.push(b);
    }
    let (_, inl) = twoview::verify(&x1, &x2, &twoview::TwoViewOptions::default(), 1).unwrap();
    let good = (0..300).filter(|k| k % 5 != 0 && inl[*k]).count();
    let bad = (0..300).filter(|k| k % 5 == 0 && inl[*k]).count();
    assert!(good >= 230, "good {good}");
    assert!(bad <= 10, "bad {bad}");
}

/// cameras on a ring, perturbed, recovered by the adjustment with the tie prior
#[test]
fn bundle_adjustment_recovers() {
    let mut rng = Rng::new(5);
    let truth = ring(24, 9.0, 2.0, 120.0);
    let pts: Vec<V3> = (0..600).map(|_| [gauss(&mut rng) * 0.9, 0.6 + gauss(&mut rng) * 0.4, gauss(&mut rng) * 1.8]).collect();
    let mut obs = Vec::new();
    for (i, c) in truth.iter().enumerate() {
        for (j, p) in pts.iter().enumerate() {
            // seen by the cameras within 40 degrees of the point's side
            let d = math::unit(math::sub(c.c, [0.0, 0.6, 0.0]));
            if math::dot(d, math::unit(math::sub(*p, [0.0, 0.6, 0.0]))) < -0.3 {
                continue;
            }
            if let Some(u) = c.project(*p) {
                obs.push(Obs { frame: i as u32, point: j as u32, uv: [u[0] + gauss(&mut rng) * 0.5, u[1] + gauss(&mut rng) * 0.5] });
            }
        }
    }
    let mut cams = truth.clone();
    for c in cams.iter_mut().skip(1) {
        c.r = math::mm(&math::rot([gauss(&mut rng) * 0.002, gauss(&mut rng) * 0.002, gauss(&mut rng) * 0.002]), &c.r);
        c.c = math::add(c.c, [gauss(&mut rng) * 0.02, gauss(&mut rng) * 0.02, gauss(&mut rng) * 0.02]);
        c.f *= 1.0 + gauss(&mut rng) * 0.01;
    }
    let mut p = pts.iter().map(|x| math::add(*x, [gauss(&mut rng) * 0.01, 0.0, gauss(&mut rng) * 0.01])).collect::<Vec<_>>();
    let mut opt = BaOptions::new(cams.len());
    opt.tie = Some(Tie { clip: (0..24).map(|i| i / 8).collect(), n_clips: 3, s_frame: 0.02, s_clip: 0.02, held: Some((2400.0, 0.0005)) });
    let rep = adjust(&mut cams, &mut p, &obs, &opt);
    assert!(rep.reproj_px < 0.8, "reproj {}", rep.reproj_px);
    // the shape up to a similarity: compare angles between cameras
    let worst = (0..24).map(|i| math::angle_deg(&math::mm(&math::tr(&cams[0].r), &cams[i].r), &math::mm(&math::tr(&truth[0].r), &truth[i].r))).fold(0.0, f64::max);
    assert!(worst < 0.05, "worst relative rotation {worst}");
    let fs: Vec<f64> = cams.iter().map(|c| (c.f / 2400.0 - 1.0).abs()).collect();
    assert!(fs.iter().cloned().fold(0.0, f64::max) < 0.01, "{fs:?}");
}

fn blob_picture(w: usize, h: usize, seed: u64, dx: usize, dy: usize) -> Gray {
    let mut rng = Rng::new(seed);
    let blobs: Vec<(f64, f64, f64, f64)> = (0..120)
        .map(|_| (uniform(&mut rng) * w as f64, uniform(&mut rng) * h as f64, 2.0 + uniform(&mut rng) * 6.0, uniform(&mut rng) * 2.0 - 1.0))
        .collect();
    let mut px = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = ((x + dx) as f64, (y + dy) as f64);
            let mut v = 0.5;
            for &(bx, by, s, a) in &blobs {
                let d2 = (fx - bx).powi(2) + (fy - by).powi(2);
                if d2 < 25.0 * s * s {
                    v += 0.25 * a * (-d2 / (2.0 * s * s)).exp();
                }
            }
            px[y * w + x] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Gray { w, h, px }
}

#[test]
fn gpu_records_make_the_cpu_features() {
    // the CPU's own records (the GPU's format), reversed as an unordered GPU would give them: finish must sort them
    // back and give sift() exactly, mask and all
    let a = blob_picture(240, 200, 3, 0, 0);
    let mask = Mask { w: 240, h: 200, on: (0..240 * 200).map(|i| (i % 240) > 30 && (i / 240) < 150).collect() };
    let opt = SiftOptions { margin: 16, ..SiftOptions::default() };
    let want = sift(&a, Some(&mask), &opt);
    let (origin, recs) = gpusift::cpu_records(&a, Some(&mask), &opt).unwrap();
    let n = u32::from_le_bytes(recs[0..4].try_into().unwrap()) as usize;
    assert!(n > want.len() && want.len() > 50, "{n} records, {} features", want.len());
    let w = 4 * gpusift::REC_WORDS;
    let mut rev = recs[0..4].to_vec();
    for r in (0..n).rev() {
        rev.extend_from_slice(&recs[4 + r * w..4 + (r + 1) * w]);
    }
    let got = gpusift::finish(&rev, Some(&mask), origin, &opt).unwrap();
    assert_eq!(got.to_bytes(), want.to_bytes());
    // and the job: the box, the kernels, the picture
    let (o2, job) = gpusift::job(&a, Some(&mask), &opt).unwrap();
    assert_eq!(o2, origin);
    let word = |i: usize| u32::from_le_bytes(job[4 * i..4 * i + 4].try_into().unwrap());
    assert_eq!((word(0), word(13)), (gpusift::JOB_VERSION, 1 + opt.levels as u32 + 2));
    let (bw, bh) = (word(3) as usize, word(4) as usize);
    assert_eq!(word(17), word(16) + (bw * bh) as u32);
    assert_eq!(job.len(), 4 * word(17) as usize + (bw * bh).div_ceil(4) * 4);
    // the widened mask holds every keypoint the CPU keeps
    let near = &job[4 * word(17) as usize..];
    assert!(want.kp.iter().all(|k| near[(k.y.floor() as usize - origin.1) * bw + k.x.floor() as usize - origin.0] == 1));
}

#[test]
fn sift_matches_a_shifted_picture() {
    let a = blob_picture(240, 200, 1, 0, 0);
    let b = blob_picture(240, 200, 1, 13, 7);
    let opt = SiftOptions::default();
    let fa = sift(&a, None, &opt);
    let fb = sift(&b, None, &opt);
    assert!(fa.len() > 50, "features {}", fa.len());
    let m = match_pair(&Desc16::new(&fa), &Desc16::new(&fb), &MatchOptions::default());
    assert!(m.len() > 30, "matches {}", m.len());
    let good = m
        .iter()
        .filter(|(i, j)| {
            let (p, q) = (fa.kp[*i as usize], fb.kp[*j as usize]);
            // (localisation goes with scale: a tenth of it, at least 0.3 px; near the border the shift changes content)
            let tol = (0.15 * p.scale).max(0.3);
            ((p.x - q.x - 13.0).abs() < tol) && ((p.y - q.y - 7.0).abs() < tol)
        })
        .count();
    assert!(good as f64 > 0.95 * m.len() as f64, "{good} of {}", m.len());
    // a mask keeps keypoints inside only
    let mask = Mask { w: 240, h: 200, on: (0..240 * 200).map(|i| (i % 240) < 120).collect() };
    let fm = sift(&a, Some(&mask), &opt);
    assert!(fm.kp.iter().all(|k| k.x < 120.0) && fm.len() > 10);
}

#[test]
fn shell_by_size_not_distance() {
    use splatweave_cameras::shell::{off, off_shell, ShellView};
    // five views on a ring; view 2 is 25% further away with a 20% longer lens (the same size in its picture: kept);
    // view 4 is 25% further away with the same lens (the object 20% smaller: dropped)
    let near = |i: usize| (0..5).filter(|&k| k != i).collect::<Vec<_>>();
    let mut v: Vec<ShellView> = (0..5).map(|i| ShellView { f: 2400.0, distance: 9.0, placed: true, near: near(i) }).collect();
    v[2].distance = 9.0 * 1.25;
    v[2].f = 2400.0 * 1.25;
    v[4].distance = 9.0 * 1.25;
    let o = off_shell(&v);
    assert!(o[2] < 1e-12, "{o:?}");
    assert!((o[4] - 0.25).abs() < 1e-12, "{o:?}");
    assert_eq!(off(&v, 0.15), vec![4]);
}

#[test]
fn points_from_the_match_graph() {
    use splatweave_cameras::geom::TriOptions;
    use splatweave_cameras::sift::{Features, Keypoint};
    use splatweave_cameras::tri::{Graph, Tri};
    // 8 cameras on an arc, 200 points each seen by every camera; keypoint k of each frame is point k. Matches join
    // consecutive frames, plus a stray match per pair that joins two different points (union-find would merge them).
    let mut rng = Rng::new(11);
    let cams = ring(8, 9.0, 2.0, 60.0);
    let pts: Vec<V3> = (0..200).map(|_| [gauss(&mut rng) * 0.9, 0.6 + gauss(&mut rng) * 0.4, gauss(&mut rng) * 0.9]).collect();
    let feats: Vec<Features> = cams
        .iter()
        .map(|c| Features {
            kp: pts.iter().map(|p| {
                let u = c.project(*p).unwrap();
                Keypoint { x: (u[0] + gauss(&mut rng) * 0.3) as f32, y: (u[1] + gauss(&mut rng) * 0.3) as f32, scale: 2.0, angle: 0.0 }
            }).collect(),
            desc: vec![0; 200 * 128],
        })
        .collect();
    let mut matches = Vec::new();
    for a in 0..8usize {
        for b in a + 1..(a + 3).min(8) {
            let mut m: Vec<(u32, u32)> = (0..200u32).map(|k| (k, k)).collect();
            m.push((a as u32 * 7 % 200, (a as u32 * 7 + 100) % 200));
            matches.push(((a, b), m));
        }
    }
    let n_kp = vec![200usize; 8];
    let g = Graph::new(&n_kp, &matches);
    let known: Vec<Option<Cam>> = cams.iter().map(|c| Some(*c)).collect();
    let mut tri = Tri::new(&g, &feats, TriOptions::default());
    for f in 0..8 {
        tri.create(&known, f);
    }
    let (n_pts, n_obs) = tri.count();
    let pts_out = tri.export();
    // every point holds one keypoint index across frames (no stray joins), and sits where the truth is
    let mut good = 0;
    for p in pts_out.iter().flatten() {
        let k0 = p.1[0].1;
        assert!(p.1.iter().all(|o| o.1 == k0), "a point joins different keypoints: {:?}", p.1);
        assert!(math::norm(math::sub(p.0, pts[k0 as usize])) < 0.05, "point {k0} misplaced");
        if p.1.len() == 8 {
            good += 1;
        }
    }
    assert!(n_pts <= 202 && good >= 190, "points {n_pts}, seen by all 8: {good}, observations {n_obs}");
    // a frame placed again from the points its matches hold
    let corr = tri.correspondences(5);
    assert!(corr.len() >= 190);
    let xs: Vec<V3> = corr.iter().map(|&(_, p)| tri.xyz[p]).collect();
    let uv: Vec<[f64; 2]> = corr.iter().map(|&(k, _)| [feats[5].kp[k as usize].x as f64, feats[5].kp[k as usize].y as f64]).collect();
    let (c, _) = pnp::pnp_ransac(&xs, &uv, cams[5].f, cams[5].pp, &pnp::PnpOptions::default(), 3).unwrap();
    assert!(math::angle_deg(&c.r, &cams[5].r) < 0.05);
}
