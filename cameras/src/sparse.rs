//! A block-sparse symmetric positive definite solver for the reduced camera system: nodes of small dense blocks (7 for
//! a camera, 1 for a latent focal), a minimum-degree elimination order found on bitsets, the fill pattern from that
//! elimination, and a right-looking block Cholesky: the first columns block by block, the last ones (which the
//! elimination leaves nearly full) as one dense matrix with a blocked kernel. Wide sparse columns, the dense kernel and
//! the assembly (add_parallel) run on threads where there are threads, every entry summed in the same order as on
//! one thread.

use crate::par::{self, Disjoint};

pub struct Pattern {
    pub n: usize,
    /// order[k] = the node eliminated k-th
    pub order: Vec<usize>,
    /// pos[node] = k
    pub pos: Vec<usize>,
    /// for each position k, the positions (> k, ascending) of the rows below the diagonal
    pub rows: Vec<Vec<usize>>,
}

/// The elimination order (minimum degree, ties to the lower node) and the fill pattern of the graph on n nodes.
pub fn analyse(n: usize, edges: &[(usize, usize)]) -> Pattern {
    let words = n.div_ceil(64).max(1);
    let mut adj = vec![0u64; n * words];
    let set = |adj: &mut [u64], a: usize, b: usize| adj[a * words + b / 64] |= 1u64 << (b % 64);
    for &(a, b) in edges {
        if a != b {
            set(&mut adj, a, b);
            set(&mut adj, b, a);
        }
    }
    let mut alive = vec![true; n];
    let mut deg: Vec<u32> = (0..n).map(|i| adj[i * words..(i + 1) * words].iter().map(|w| w.count_ones()).sum()).collect();
    let mut order = Vec::with_capacity(n);
    let mut struct_nodes: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut nb_words = vec![0u64; words];
    for _ in 0..n {
        let mut v = usize::MAX;
        let mut dv = u32::MAX;
        for i in 0..n {
            if alive[i] && deg[i] < dv {
                dv = deg[i];
                v = i;
            }
        }
        nb_words.copy_from_slice(&adj[v * words..(v + 1) * words]);
        let mut nbs = Vec::with_capacity(dv as usize);
        for (wi, &w) in nb_words.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let t = w.trailing_zeros() as usize;
                nbs.push(wi * 64 + t);
                w &= w - 1;
            }
        }
        for &u in &nbs {
            let row = &mut adj[u * words..(u + 1) * words];
            for k in 0..words {
                row[k] |= nb_words[k];
            }
            row[u / 64] &= !(1u64 << (u % 64));
            row[v / 64] &= !(1u64 << (v % 64));
            deg[u] = row.iter().map(|w| w.count_ones()).sum();
        }
        alive[v] = false;
        struct_nodes[v] = nbs;
        order.push(v);
    }
    let mut pos = vec![0usize; n];
    for (k, &v) in order.iter().enumerate() {
        pos[v] = k;
    }
    let rows = order
        .iter()
        .map(|&v| {
            let mut r: Vec<usize> = struct_nodes[v].iter().map(|&u| pos[u]).collect();
            r.sort_unstable();
            r
        })
        .collect();
    Pattern { n, order, pos, rows }
}

/// The matrix, then its factor, stored by elimination position: for the sparse part, the diagonal block then each
/// row block below it; the last nodes, which the elimination leaves fully connected, as one dense lower triangle
/// (factored by a blocked kernel: an orbit's reduced camera system fills in to nearly dense).
pub struct BlockChol {
    pub pat: Pattern,
    /// dims[node]
    pub dims: Vec<usize>,
    /// offset of each node's unknowns in the caller's vectors
    pub base: Vec<usize>,
    /// first position of the dense tail (n: none)
    k0: usize,
    /// per position k < k0: the data (diag d_k x d_k, then the row blocks d_i x d_k, row-major)
    data: Vec<Vec<f64>>,
    /// per position k < k0: offset in data[k] of each row block (parallel to pat.rows[k])
    offs: Vec<Vec<usize>>,
    /// per position p >= k0: offset of its unknowns in the dense tail
    toff: Vec<usize>,
    m: usize,
    dense: Vec<f64>,
    /// the last factor's time (ms): sparse part, dense tail
    pub factor_ms: (f64, f64),
}

const NB: usize = 48;
/// Sparse columns with at least this many row blocks update their targets on threads.
const PAR_ROWS: usize = 16;
/// How many times faster a multiply-add runs in the dense tail's blocked kernel than in the sparse part's block loops
/// (a model constant: it must not depend on the threads, so that every build factors alike).
const DENSE_GAIN: f64 = 4.0;
/// The largest dense tail (unknowns): 6000^2 doubles = 288 MB.
const DENSE_MAX: usize = 6000;

/// Where the dense tail starts (supernodal amalgamation, in one cut): the position k0 that minimises the sparse
/// columns' update work before it plus the dense factor's work (m^3 / 6) after it, divided by DENSE_GAIN. The last
/// columns of an orbit's reduced camera system are nearly full but not quite; block by block they cost far more
/// than as one dense matrix, zeros included. n: no dense tail.
fn dense_start(pat: &Pattern, dims: &[usize]) -> usize {
    let n = pat.n;
    let d = |p: usize| dims[pat.order[p]] as f64;
    // sparse work of each column: its width times the square of its rows' unknowns, halved
    let mut sparse = vec![0.0f64; n + 1];
    for k in 0..n {
        let r: f64 = pat.rows[k].iter().map(|&p| d(p)).sum::<f64>() + d(k);
        sparse[k + 1] = sparse[k] + d(k) * r * r / 2.0;
    }
    let (mut best, mut best_cost) = (n, sparse[n]);
    let mut m = 0.0;
    for k0 in (0..n).rev() {
        m += d(k0);
        if m > DENSE_MAX as f64 {
            break;
        }
        let cost = sparse[k0] + m * m * m / 6.0 / DENSE_GAIN;
        if cost < best_cost {
            best = k0;
            best_cost = cost;
        }
    }
    if n - best < 8 {
        n
    } else {
        best
    }
}

impl BlockChol {
    pub fn new(pat: Pattern, dims: Vec<usize>) -> Self {
        let n = pat.n;
        let mut base = vec![0usize; n];
        let mut acc = 0;
        for i in 0..n {
            base[i] = acc;
            acc += dims[i];
        }
        let k0 = dense_start(&pat, &dims);
        let mut toff = Vec::with_capacity(n - k0);
        let mut m = 0;
        for p in k0..n {
            toff.push(m);
            m += dims[pat.order[p]];
        }
        let mut data = Vec::with_capacity(k0);
        let mut offs = Vec::with_capacity(k0);
        for k in 0..k0 {
            let dk = dims[pat.order[k]];
            let mut o = dk * dk;
            let mut ofs = Vec::with_capacity(pat.rows[k].len());
            for &p in &pat.rows[k] {
                ofs.push(o);
                o += dims[pat.order[p]] * dk;
            }
            data.push(vec![0.0; o]);
            offs.push(ofs);
        }
        BlockChol { pat, dims, base, k0, data, offs, toff, m, dense: vec![0.0; m * m], factor_ms: (0.0, 0.0) }
    }

    pub fn size(&self) -> usize {
        self.dims.iter().sum()
    }

    /// (sparse values, dense tail size)
    pub fn shape(&self) -> (usize, usize) {
        (self.data.iter().map(|d| d.len()).sum(), self.m)
    }

    pub fn clear(&mut self) {
        for d in &mut self.data {
            for v in d.iter_mut() {
                *v = 0.0;
            }
        }
        for v in self.dense.iter_mut() {
            *v = 0.0;
        }
    }

    #[inline]
    fn find(&self, k: usize, p: usize) -> usize {
        let r = &self.pat.rows[k];
        let i = r.binary_search(&p).expect("block outside the pattern");
        self.offs[k][i]
    }

    #[inline]
    fn t(&self, p: usize) -> usize {
        self.toff[p - self.k0]
    }

    /// A += the block (node a rows, node b columns; da x db row-major), and its transpose where a != b.
    pub fn add(&mut self, a: usize, b: usize, blk: &[f64]) {
        let (dp, dn) = (Disjoint(self.data.as_mut_ptr()), Disjoint(self.dense.as_mut_ptr()));
        let me = &*self;
        // SAFETY: the pointers come from this matrix's storage, borrowed mutably here
        unsafe { me.add_raw(dp, dn, a, b, blk) }
    }

    /// Add many blocks, on threads where there are threads. `blocks(owns, add)` must make every block in the same
    /// order on every call and pass to add(a, b, block) only the blocks owns(a, b) allows. Each thread owns the storage
    /// of some sparse columns and dense-tail rows, so every entry receives its additions in the order `blocks` makes
    /// them: bit for bit the sums of adding them one by one, whatever the threads.
    pub fn add_parallel<G>(&mut self, blocks: G)
    where
        G: Fn(&dyn Fn(usize, usize) -> bool, &mut dyn FnMut(usize, usize, &[f64])) + Sync,
    {
        let parts = par::threads();
        let (dp, dn) = (Disjoint(self.data.as_mut_ptr()), Disjoint(self.dense.as_mut_ptr()));
        let me = &*self;
        par::each(parts, |t| {
            let owns = |a: usize, b: usize| me.owner(a, b) % parts == t;
            // SAFETY: a thread adds only blocks whose storage it owns (owner), so no two threads write one entry
            let mut add = |a: usize, b: usize, blk: &[f64]| unsafe { me.add_raw(dp, dn, a, b, blk) };
            blocks(&owns, &mut add);
        });
    }

    /// the position whose storage holds block (a, b): its sparse column, or its row in the dense tail
    fn owner(&self, a: usize, b: usize) -> usize {
        let (pa, pb) = (self.pat.pos[a], self.pat.pos[b]);
        if pa >= self.k0 && pb >= self.k0 {
            pa.max(pb)
        } else {
            pa.min(pb)
        }
    }

    /// # Safety
    /// `dp` and `dn` point at this matrix's column data and dense tail, and nothing else writes the block's storage.
    unsafe fn add_raw(&self, dp: Disjoint<Vec<f64>>, dn: Disjoint<f64>, a: usize, b: usize, blk: &[f64]) {
        let (pa, pb) = (self.pat.pos[a], self.pat.pos[b]);
        let (da, db) = (self.dims[a], self.dims[b]);
        let m = self.m;
        if pa >= self.k0 && pb >= self.k0 {
            let (ta, tb) = (self.t(pa), self.t(pb));
            if pa >= pb {
                for i in 0..da {
                    for j in 0..db {
                        *dn.get().add((ta + i) * m + tb + j) += blk[i * db + j];
                    }
                }
            } else {
                for i in 0..da {
                    for j in 0..db {
                        *dn.get().add((tb + j) * m + ta + i) += blk[i * db + j];
                    }
                }
            }
        } else if pa == pb {
            let d = &mut *dp.get().add(pa);
            for i in 0..da * db {
                d[i] += blk[i];
            }
        } else if pa > pb {
            let o = self.find(pb, pa);
            let d = &mut (&mut *dp.get().add(pb))[o..o + da * db];
            for i in 0..da * db {
                d[i] += blk[i];
            }
        } else {
            // store the transpose (b rows, a columns) in column pa
            let o = self.find(pa, pb);
            let d = &mut (&mut *dp.get().add(pa))[o..o + da * db];
            for i in 0..da {
                for j in 0..db {
                    d[j * da + i] += blk[i * db + j];
                }
            }
        }
    }

    /// add to one diagonal entry of node a
    pub fn add_diag(&mut self, a: usize, i: usize, v: f64) {
        let pa = self.pat.pos[a];
        if pa >= self.k0 {
            let t = self.t(pa) + i;
            self.dense[t * self.m + t] += v;
            return;
        }
        let da = self.dims[a];
        self.data[pa][i * da + i] += v;
    }

    pub fn diag(&self, a: usize, i: usize) -> f64 {
        let pa = self.pat.pos[a];
        if pa >= self.k0 {
            let t = self.t(pa) + i;
            return self.dense[t * self.m + t];
        }
        let da = self.dims[a];
        self.data[pa][i * da + i]
    }

    /// set row and column (node a, index i) to the identity's
    pub fn pin(&mut self, a: usize, i: usize) {
        let pa = self.pat.pos[a];
        let m = self.m;
        if pa >= self.k0 {
            let t = self.t(pa) + i;
            for j in 0..m {
                self.dense[t * m + j] = 0.0;
                self.dense[j * m + t] = 0.0;
            }
            self.dense[t * m + t] = 1.0;
        } else {
            let da = self.dims[a];
            {
                let d = &mut self.data[pa];
                for j in 0..da {
                    d[i * da + j] = 0.0;
                    d[j * da + i] = 0.0;
                }
                d[i * da + i] = 1.0;
            }
            for r in 0..self.pat.rows[pa].len() {
                let p = self.pat.rows[pa][r];
                let dr = self.dims[self.pat.order[p]];
                let o = self.offs[pa][r];
                for x in 0..dr {
                    self.data[pa][o + x * da + i] = 0.0;
                }
            }
        }
        // blocks where a is the row: in earlier sparse columns k with pa in rows[k]
        for k in 0..pa.min(self.k0) {
            if let Ok(r) = self.pat.rows[k].binary_search(&pa) {
                let dk = self.dims[self.pat.order[k]];
                let o = self.offs[k][r];
                for y in 0..dk {
                    self.data[k][o + i * dk + y] = 0.0;
                }
            }
        }
    }

    /// In-place Cholesky. false if the matrix is not positive definite.
    pub fn factor(&mut self) -> bool {
        let t0 = crate::clock::now_ms();
        let ok = self.factor_sparse();
        let t1 = crate::clock::now_ms();
        let ok = ok && dense_cholesky(&mut self.dense, self.m);
        self.factor_ms = (t1 - t0, crate::clock::now_ms() - t1);
        ok
    }

    /// the sparse part's columns, and their updates to the dense tail
    fn factor_sparse(&mut self) -> bool {
        let m = self.m;
        for k in 0..self.k0 {
            let dk = self.dims[self.pat.order[k]];
            // diagonal block
            {
                let d = &mut self.data[k];
                for j in 0..dk {
                    let mut s = d[j * dk + j];
                    for t in 0..j {
                        s -= d[j * dk + t] * d[j * dk + t];
                    }
                    if !(s > 0.0) || !s.is_finite() {
                        return false;
                    }
                    let s = s.sqrt();
                    d[j * dk + j] = s;
                    for i in j + 1..dk {
                        let mut v = d[i * dk + j];
                        for t in 0..j {
                            v -= d[i * dk + t] * d[j * dk + t];
                        }
                        d[i * dk + j] = v / s;
                    }
                }
            }
            // row blocks: B <- B L^-T
            let nr = self.pat.rows[k].len();
            {
                let (diag, rest) = self.data[k].split_at_mut(dk * dk);
                let mut o = 0;
                for r in 0..nr {
                    let dr = self.dims[self.pat.order[self.pat.rows[k][r]]];
                    for x in 0..dr {
                        let row = &mut rest[o + x * dk..o + x * dk + dk];
                        for j in 0..dk {
                            let mut v = row[j];
                            for t in 0..j {
                                v -= row[t] * diag[j * dk + t];
                            }
                            row[j] = v / diag[j * dk + j];
                        }
                    }
                    o += dr * dk;
                }
            }
            if nr == 0 {
                continue;
            }
            // updates: A_ij -= L_ik L_jk^T for i >= j in rows[k]. Each row block j has its own targets (column j's
            // blocks, or column j of the dense tail), so wide columns update them on threads: the same sums either way.
            let colk = std::mem::take(&mut self.data[k]);
            let (dp, dn) = (Disjoint(self.data.as_mut_ptr()), Disjoint(self.dense.as_mut_ptr()));
            let me = &*self;
            let (rows_k, offs_k) = (&me.pat.rows[k], &me.offs[k]);
            let update = |b: usize| {
                let pj = rows_k[b];
                let dj = me.dims[me.pat.order[pj]];
                let lj = &colk[offs_k[b]..offs_k[b] + dj * dk];
                if pj >= me.k0 {
                    // the target is in the dense tail, and so are the rows below it
                    let tj = me.t(pj);
                    for (a, &pi) in rows_k.iter().enumerate().skip(b) {
                        let di = me.dims[me.pat.order[pi]];
                        let li = &colk[offs_k[a]..offs_k[a] + di * dk];
                        let ti = me.t(pi);
                        for x in 0..di {
                            let ymax = if pi == pj { x + 1 } else { dj };
                            for y in 0..ymax {
                                let mut s = 0.0;
                                for t in 0..dk {
                                    s += li[x * dk + t] * lj[y * dk + t];
                                }
                                // SAFETY: column tj .. tj + dj of the tail is this b's alone
                                unsafe { *dn.get().add((ti + x) * m + tj + y) -= s };
                            }
                        }
                    }
                    return;
                }
                // SAFETY: column pj's storage is this b's alone (pj > k: not column k, which is taken out)
                let d = unsafe { &mut *dp.get().add(pj) };
                for x in 0..dj {
                    for y in 0..=x {
                        let mut s = 0.0;
                        for t in 0..dk {
                            s += lj[x * dk + t] * lj[y * dk + t];
                        }
                        d[x * dj + y] -= s;
                        if x != y {
                            d[y * dj + x] -= s;
                        }
                    }
                }
                let mut cursor = 0usize;
                for a in b + 1..rows_k.len() {
                    let pi = rows_k[a];
                    let di = me.dims[me.pat.order[pi]];
                    let li = &colk[offs_k[a]..offs_k[a] + di * dk];
                    let rj = &me.pat.rows[pj];
                    while cursor < rj.len() && rj[cursor] < pi {
                        cursor += 1;
                    }
                    debug_assert!(cursor < rj.len() && rj[cursor] == pi);
                    let o = me.offs[pj][cursor];
                    let d = &mut d[o..o + di * dj];
                    for x in 0..di {
                        for y in 0..dj {
                            let mut s = 0.0;
                            for t in 0..dk {
                                s += li[x * dk + t] * lj[y * dk + t];
                            }
                            d[x * dj + y] -= s;
                        }
                    }
                }
            };
            if nr >= PAR_ROWS {
                par::each(nr, update);
            } else {
                (0..nr).for_each(update);
            }
            self.data[k] = colk;
        }
        true
    }

    /// Solve with the factor: x (in the caller's node layout, `base` offsets) is overwritten with the solution.
    pub fn solve(&self, x: &mut [f64]) {
        let n = self.pat.n;
        let m = self.m;
        // forward: L y = b
        for k in 0..self.k0 {
            let node = self.pat.order[k];
            let dk = self.dims[node];
            let bk = self.base[node];
            let d = &self.data[k];
            for j in 0..dk {
                let mut v = x[bk + j];
                for t in 0..j {
                    v -= d[j * dk + t] * x[bk + t];
                }
                x[bk + j] = v / d[j * dk + j];
            }
            for (r, &p) in self.pat.rows[k].iter().enumerate() {
                let ni = self.pat.order[p];
                let di = self.dims[ni];
                let bi = self.base[ni];
                let o = self.offs[k][r];
                for a in 0..di {
                    let mut s = 0.0;
                    for t in 0..dk {
                        s += d[o + a * dk + t] * x[bk + t];
                    }
                    x[bi + a] -= s;
                }
            }
        }
        if m > 0 {
            // gather the tail, solve densely, scatter back
            let mut y = vec![0.0; m];
            for p in self.k0..n {
                let node = self.pat.order[p];
                let t = self.t(p);
                y[t..t + self.dims[node]].copy_from_slice(&x[self.base[node]..self.base[node] + self.dims[node]]);
            }
            let l = &self.dense;
            for i in 0..m {
                let mut v = y[i];
                let row = &l[i * m..i * m + i];
                for t in 0..i {
                    v -= row[t] * y[t];
                }
                y[i] = v / l[i * m + i];
            }
            for i in (0..m).rev() {
                let mut v = y[i];
                for t in i + 1..m {
                    v -= l[t * m + i] * y[t];
                }
                y[i] = v / l[i * m + i];
            }
            for p in self.k0..n {
                let node = self.pat.order[p];
                let t = self.t(p);
                x[self.base[node]..self.base[node] + self.dims[node]].copy_from_slice(&y[t..t + self.dims[node]]);
            }
        }
        // backward: L^T x = y
        for k in (0..self.k0).rev() {
            let node = self.pat.order[k];
            let dk = self.dims[node];
            let bk = self.base[node];
            let d = &self.data[k];
            for (r, &p) in self.pat.rows[k].iter().enumerate() {
                let ni = self.pat.order[p];
                let di = self.dims[ni];
                let bi = self.base[ni];
                let o = self.offs[k][r];
                for t in 0..dk {
                    let mut s = 0.0;
                    for a in 0..di {
                        s += d[o + a * dk + t] * x[bi + a];
                    }
                    x[bk + t] -= s;
                }
            }
            for j in (0..dk).rev() {
                let mut v = x[bk + j];
                for t in j + 1..dk {
                    v -= d[t * dk + j] * x[bk + t];
                }
                x[bk + j] = v / d[j * dk + j];
            }
        }
    }

    /// values stored (sparse part plus the dense tail's triangle), a report number
    pub fn stored(&self) -> usize {
        self.data.iter().map(|d| d.len()).sum::<usize>() + self.m * (self.m + 1) / 2
    }
}

/// Blocked right-looking Cholesky of the lower triangle of a row-major m x m matrix. Every sum runs in a fixed order
/// (no reassociation), so every target gives the same bits.
pub fn dense_cholesky(a: &mut [f64], m: usize) -> bool {
    let mut kb = 0;
    while kb < m {
        let ke = (kb + NB).min(m);
        // the panel's diagonal block
        for j in kb..ke {
            let mut s = a[j * m + j];
            for t in kb..j {
                s -= a[j * m + t] * a[j * m + t];
            }
            if !(s > 0.0) || !s.is_finite() {
                return false;
            }
            let s = s.sqrt();
            a[j * m + j] = s;
            for i in j + 1..ke {
                let mut v = a[i * m + j];
                for t in kb..j {
                    v -= a[i * m + t] * a[j * m + t];
                }
                a[i * m + j] = v / s;
            }
        }
        // the panel below it
        for i in ke..m {
            for j in kb..ke {
                let mut v = a[i * m + j];
                for t in kb..j {
                    v -= a[i * m + t] * a[j * m + t];
                }
                a[i * m + j] = v / a[j * m + j];
            }
        }
        // the trailing matrix: A[i][j] -= sum_t P[i][t] P[j][t], 4 x 4 at a time, rows in groups of 4 (on threads
        // natively: each entry is still summed by one thread in the same order)
        let w = ke - kb;
        let rows = m - ke;
        let mut panel = vec![0.0; rows * w];
        for r in 0..rows {
            panel[r * w..r * w + w].copy_from_slice(&a[(ke + r) * m + kb..(ke + r) * m + ke]);
        }
        let kernel = |c: usize, chunk: &mut [f64]| {
            let i = ke + 4 * c;
            let ib = chunk.len() / m;
            let mut j = ke;
            while j < i + ib {
                let jb = (m - j).min(4);
                let mut acc = [[0.0f64; 4]; 4];
                for t in 0..w {
                    let mut pj = [0.0; 4];
                    for y in 0..jb {
                        pj[y] = panel[(j + y - ke) * w + t];
                    }
                    for x in 0..ib {
                        let pi = panel[(i + x - ke) * w + t];
                        for y in 0..4 {
                            acc[x][y] += pi * pj[y];
                        }
                    }
                }
                for x in 0..ib {
                    for y in 0..jb {
                        if j + y <= i + x {
                            chunk[x * m + j + y] -= acc[x][y];
                        }
                    }
                }
                j += 4;
            }
        };
        #[cfg(feature = "threads")]
        {
            use rayon::prelude::*;
            a[ke * m..].par_chunks_mut(4 * m).enumerate().for_each(|(c, chunk)| kernel(c, chunk));
        }
        #[cfg(not(feature = "threads"))]
        {
            a[ke * m..].chunks_mut(4 * m).enumerate().for_each(|(c, chunk)| kernel(c, chunk));
        }
        kb = ke;
    }
    true
}
