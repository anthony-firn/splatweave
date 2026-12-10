//! Points from the correspondence graph, built with the cameras as COLMAP's triangulator builds them, not by joining
//! every match (on c5's 574 frames, union-find joins 158,460 of 224,000 observations into one "track" through stray
//! matches). A point is created from one keypoint and its direct matches (RANSAC over the frames that have cameras,
//! at most one keypoint a frame), then completed through matches of matches (up to COMPLETE_DEPTH steps) wherever
//! it reprojects within the error, and re-estimated on all of them.

use crate::geom::{self, Cam, TriOptions};
use crate::math::V3;
use crate::pipeline::PairMatches;
use crate::sift::Features;

const NONE: u32 = u32::MAX;
const COMPLETE_DEPTH: usize = 4;

/// The correspondence graph: a node is (frame, keypoint), an edge a verified match.
pub struct Graph {
    pub off: Vec<usize>,
    start: Vec<usize>,
    adj: Vec<u32>,
}

impl Graph {
    pub fn new(n_kp: &[usize], matches: &[PairMatches]) -> Graph {
        let mut off = vec![0usize; n_kp.len() + 1];
        for i in 0..n_kp.len() {
            off[i + 1] = off[i] + n_kp[i];
        }
        let nn = off[n_kp.len()];
        let mut deg = vec![0usize; nn + 1];
        for ((a, b), m) in matches {
            for &(i, j) in m {
                deg[off[*a] + i as usize] += 1;
                deg[off[*b] + j as usize] += 1;
            }
        }
        let mut start = vec![0usize; nn + 1];
        for k in 0..nn {
            start[k + 1] = start[k] + deg[k];
        }
        let mut fill = start.clone();
        let mut adj = vec![0u32; start[nn]];
        for ((a, b), m) in matches {
            for &(i, j) in m {
                let x = off[*a] + i as usize;
                let y = off[*b] + j as usize;
                adj[fill[x]] = y as u32;
                fill[x] += 1;
                adj[fill[y]] = x as u32;
                fill[y] += 1;
            }
        }
        for k in 0..nn {
            adj[start[k]..start[k + 1]].sort_unstable();
        }
        Graph { off, start, adj }
    }
    #[inline]
    pub fn frame(&self, node: u32) -> usize {
        self.off.partition_point(|&o| o <= node as usize) - 1
    }
    #[inline]
    pub fn kp(&self, node: u32) -> u32 {
        (node as usize - self.off[self.frame(node)]) as u32
    }
    #[inline]
    pub fn nb(&self, node: u32) -> &[u32] {
        &self.adj[self.start[node as usize]..self.start[node as usize + 1]]
    }
    pub fn nodes(&self, f: usize) -> std::ops::Range<u32> {
        self.off[f] as u32..self.off[f + 1] as u32
    }
    pub fn len(&self) -> usize {
        *self.off.last().unwrap()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The points and which node each observation is.
pub struct Tri<'a> {
    pub g: &'a Graph,
    feats: &'a [Features],
    pub opt: TriOptions,
    pub point_of: Vec<u32>,
    pub xyz: Vec<V3>,
    /// observations (nodes) of each point; an empty list is a point removed
    pub obs: Vec<Vec<u32>>,
}

impl<'a> Tri<'a> {
    pub fn new(g: &'a Graph, feats: &'a [Features], opt: TriOptions) -> Self {
        Tri { g, feats, opt, point_of: vec![NONE; g.len()], xyz: Vec::new(), obs: Vec::new() }
    }

    #[inline]
    pub fn uv(&self, node: u32) -> [f64; 2] {
        let f = self.g.frame(node);
        let k = self.feats[f].kp[node as usize - self.g.off[f]];
        [k.x as f64, k.y as f64]
    }

    fn err2(&self, cams: &[Option<Cam>], x: V3, node: u32) -> f64 {
        let f = self.g.frame(node);
        match cams[f].and_then(|c| c.project(x)) {
            Some(u) => {
                let q = self.uv(node);
                (u[0] - q[0]) * (u[0] - q[0]) + (u[1] - q[1]) * (u[1] - q[1])
            }
            None => f64::INFINITY,
        }
    }

    /// RANSAC on candidate nodes (posed frames). -> point and its inliers, one node a frame (the nearest)
    fn fit(&self, cams: &[Option<Cam>], cand: &[u32], seed: u64) -> Option<(V3, Vec<u32>)> {
        let cs: Vec<Cam> = cand.iter().map(|&v| cams[self.g.frame(v)].unwrap()).collect();
        let ob: Vec<(usize, [f64; 2])> = cand.iter().enumerate().map(|(k, &v)| (k, self.uv(v))).collect();
        let (x, inl) = geom::triangulate_track(&cs, &ob, &self.opt, seed)?;
        let mut best: Vec<(usize, f64, u32)> = Vec::new();
        for (k, &v) in cand.iter().enumerate() {
            if !inl[k] {
                continue;
            }
            let f = self.g.frame(v);
            let e = self.err2(cams, x, v);
            match best.iter_mut().find(|b| b.0 == f) {
                Some(b) if e < b.1 => *b = (f, e, v),
                Some(_) => {}
                None => best.push((f, e, v)),
            }
        }
        if best.len() < 2 {
            return None;
        }
        let mut nodes: Vec<u32> = best.iter().map(|b| b.2).collect();
        nodes.sort_unstable();
        Some((x, nodes))
    }

    /// re-estimate a point on its observations; drop those past the error (the point goes when fewer than 2 remain)
    fn refit(&mut self, cams: &[Option<Cam>], p: usize) {
        let nodes = self.obs[p].clone();
        let cs: Vec<Cam> = nodes.iter().map(|&v| cams[self.g.frame(v)].unwrap()).collect();
        let qs: Vec<[f64; 2]> = nodes.iter().map(|&v| self.uv(v)).collect();
        let th = self.opt.max_error * self.opt.max_error;
        if let Some(x) = geom::triangulate(&cs, &qs) {
            let keep: Vec<u32> = nodes.iter().copied().filter(|&v| self.err2(cams, x, v) <= th).collect();
            if keep.len() >= 2 {
                for &v in &nodes {
                    if !keep.contains(&v) {
                        self.point_of[v as usize] = NONE;
                    }
                }
                self.xyz[p] = x;
                self.obs[p] = keep;
                return;
            }
        }
        if nodes.len() >= 2 && self.obs[p].iter().all(|&v| self.err2(cams, self.xyz[p], v) <= th) {
            return;
        }
        for &v in &nodes {
            self.point_of[v as usize] = NONE;
        }
        self.obs[p].clear();
    }

    fn has_frame(&self, p: usize, f: usize) -> bool {
        self.obs[p].iter().any(|&v| self.g.frame(v) == f)
    }

    /// add to point p, through matches of its observations, every free node of a posed frame it does not hold yet
    /// that it reprojects into within the error
    fn complete(&mut self, cams: &[Option<Cam>], p: usize) {
        let th = self.opt.max_error * self.opt.max_error;
        let mut frontier: Vec<u32> = self.obs[p].clone();
        for _ in 0..COMPLETE_DEPTH {
            let mut next = Vec::new();
            for &u in &frontier {
                for &v in self.g.nb(u) {
                    if self.point_of[v as usize] != NONE {
                        continue;
                    }
                    let f = self.g.frame(v);
                    if cams[f].is_none() || self.has_frame(p, f) {
                        continue;
                    }
                    if self.err2(cams, self.xyz[p], v) <= th {
                        self.point_of[v as usize] = p as u32;
                        self.obs[p].push(v);
                        next.push(v);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        self.obs[p].sort_unstable();
    }

    /// new points seeded at the free nodes of frame f (posed), from their direct matches in posed frames
    pub fn create(&mut self, cams: &[Option<Cam>], f: usize) {
        if cams[f].is_none() {
            return;
        }
        for node in self.g.nodes(f) {
            if self.point_of[node as usize] != NONE {
                continue;
            }
            let mut cand: Vec<u32> = vec![node];
            for &v in self.g.nb(node) {
                if self.point_of[v as usize] == NONE && cams[self.g.frame(v)].is_some() && self.g.frame(v) != f {
                    cand.push(v);
                }
            }
            if cand.len() < 2 {
                continue;
            }
            let Some((x, nodes)) = self.fit(cams, &cand, node as u64) else { continue };
            let p = self.xyz.len();
            for &v in &nodes {
                self.point_of[v as usize] = p as u32;
            }
            self.xyz.push(x);
            self.obs.push(nodes);
            self.complete(cams, p);
            self.refit(cams, p);
        }
    }

    /// observations of frame f (posed) added to the points its free nodes' matches already hold
    pub fn extend(&mut self, cams: &[Option<Cam>], f: usize) {
        let th = self.opt.max_error * self.opt.max_error;
        for node in self.g.nodes(f) {
            if self.point_of[node as usize] != NONE {
                continue;
            }
            let mut best: Option<(f64, usize)> = None;
            for &v in self.g.nb(node) {
                let p = self.point_of[v as usize];
                if p == NONE || self.has_frame(p as usize, f) {
                    continue;
                }
                let e = self.err2(cams, self.xyz[p as usize], node);
                if e <= th && best.map_or(true, |b| e < b.0) {
                    best = Some((e, p as usize));
                }
            }
            if let Some((_, p)) = best {
                self.point_of[node as usize] = p as u32;
                self.obs[p].push(node);
                self.obs[p].sort_unstable();
            }
        }
    }

    /// 2D-3D correspondences of frame f: each of its keypoints whose matches hold a point (the point with most
    /// observations among them). -> (keypoint, point)
    pub fn correspondences(&self, f: usize) -> Vec<(u32, usize)> {
        let mut out = Vec::new();
        for node in self.g.nodes(f) {
            let mut best: Option<(usize, usize)> = None;
            for &v in self.g.nb(node) {
                let p = self.point_of[v as usize];
                if p == NONE {
                    continue;
                }
                let c = self.obs[p as usize].len();
                if best.map_or(true, |b| c > b.1) {
                    best = Some((p as usize, c));
                }
            }
            if let Some((p, _)) = best {
                out.push((node - self.g.off[f] as u32, p));
            }
        }
        out
    }

    /// the points as (position, observations (frame, keypoint)) for an adjustment
    pub fn export(&self) -> Vec<Option<(V3, Vec<(u32, u32)>)>> {
        self.xyz
            .iter()
            .zip(&self.obs)
            .map(|(x, o)| if o.len() >= 2 { Some((*x, o.iter().map(|&v| (self.g.frame(v) as u32, self.g.kp(v))).collect())) } else { None })
            .collect()
    }

    pub fn count(&self) -> (usize, usize) {
        let pts = self.obs.iter().filter(|o| o.len() >= 2).count();
        let obs = self.obs.iter().filter(|o| o.len() >= 2).map(|o| o.len()).sum();
        (pts, obs)
    }

    /// observations of each frame
    pub fn per_frame(&self, n: usize) -> Vec<usize> {
        let mut c = vec![0usize; n];
        for o in self.obs.iter().filter(|o| o.len() >= 2) {
            for &v in o {
                c[self.g.frame(v)] += 1;
            }
        }
        c
    }
}
