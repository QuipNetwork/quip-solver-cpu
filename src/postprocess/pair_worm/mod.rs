//! Pair-aware worm descent for twisted ice with planted pairs, and the
//! `pw` postprocess schedule of the selected twisted-ice controls.
//!
//! Port of `pairworm.c` (`pair_worm_descent`, `defect_counts`, `crossover`),
//! the tile preparation `ice_tiles` of `descent.py`, the pair checks of
//! `pairs.py`, and `schedule_pw` of `run.py` with its default options, from
//! the research directory `new-pow/postprocess/optimizers/ice-pairs`.
//!
//! In the gauge frame a tile has charge `q = sum g s` over its four corners,
//! and the ice manifold is `q = 0` on every tile. A planted pair `(u, v)` is
//! a ferromagnetic coupler, satisfied when `s_u = s_v`. A worm flips both
//! ends of a pair as one unit, which charges the tiles at the partner, so a
//! worm is a branching walk: a stack of charged tiles, each resolved by one
//! more flip, until no tile the walk touched carries charge. The walk is
//! undone unless its exact energy change is negative, or zero within a
//! per-read flip budget, or wins a Metropolis draw at a positive
//! temperature.
//!
//! Seeding and tie order follow the source, so a fixed-work run replays the
//! research states. The schedule under [`Work::Budget`] reads the clock to
//! decide how many reads and anneal cycles run, so its result depends on the
//! host and the load. Only [`Work::Fixed`] runs are reproducible.

mod schedule;
mod walk;

use std::fmt;

use super::greedy::{DescentError, Ising};
use walk::Walk;

pub use schedule::{schedule_pw, PwOutcome, PwReport, Work};

/// Tile and pair couplers are at or above this magnitude. The weak glass is
/// below it, and crossover blocks follow only the strong couplers.
pub const STRONG_MILLI: i64 = 500;

/// The postprocess policy: the research `pw` schedule with default options.
/// Versioned apart from any family revision.
pub const PW_POLICY: &str = "ice-pairs-pw/1";

/// The CPU budget the target manifests declare for the selected cells, in
/// seconds.
pub const PW_BUDGET_SECONDS: f64 = 0.76;

/// Why pair or tile metadata cannot drive the worm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairError {
    /// A tile or pair names a node outside the model.
    Node {
        /// The node.
        node: u32,
    },
    /// A pair is not an edge of the model.
    NotCoupler {
        /// The pair position.
        index: usize,
    },
    /// A pair sits on a positive coupling.
    Antiferromagnetic {
        /// The pair position.
        index: usize,
    },
    /// Two pairs share a node, so the node would have two partners.
    Repeat {
        /// The node.
        node: u32,
    },
}

impl fmt::Display for PairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Node { node } => write!(f, "node {node} is outside the model"),
            Self::NotCoupler { index } => write!(f, "pair {index} is not an edge of the model"),
            Self::Antiferromagnetic { index } => {
                write!(f, "pair {index} is not a ferromagnetic coupler")
            }
            Self::Repeat { node } => write!(f, "node {node} is in two pairs"),
        }
    }
}

impl std::error::Error for PairError {}

/// What the tile preparation kept, as the research `counts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileCounts {
    /// Tiles whose six couplings fit a gauged antiferromagnetic K4.
    pub tiles: usize,
    /// Tiles dropped because an edge is missing or no gauge fits the signs.
    pub dropped: usize,
    /// Tile memberships dropped because the node already has two tiles.
    pub spins_over_two: usize,
    /// Planted pairs.
    pub pairs: usize,
}

/// The research `PairWorm.descend` keywords. The default is the research
/// default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WormOptions {
    /// Zero-change flips each read may accept.
    pub zero_budget: i64,
    /// Sweeps before the descent stops. A sweep without a strict improvement
    /// also stops it at zero temperature.
    pub max_sweeps: u32,
    /// Flips one walk may make before it is abandoned.
    pub max_len: usize,
    /// Run a pass from every tiled node, in shuffled order, each sweep.
    pub random_pass: bool,
    /// Units the exhaustive walk may branch over in the defect pass. Zero
    /// uses the greedy walk.
    pub defect_depth: u32,
    /// As `defect_depth`, for the random pass.
    pub random_depth: u32,
    /// The exhaustive walk cuts a branch whose running change exceeds this.
    pub prune: i64,
    /// Metropolis temperature in milli. Zero keeps only downhill and budgeted
    /// zero-change walks.
    pub temp: f64,
}

impl Default for WormOptions {
    fn default() -> Self {
        Self {
            zero_budget: 0,
            max_sweeps: 50,
            max_len: 32,
            random_pass: true,
            defect_depth: 0,
            random_depth: 0,
            prune: 6000,
            temp: 0.0,
        }
    }
}

/// The research `PairWorm.crossover` keywords. The default is the research
/// default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossoverOptions {
    /// Sign-align each pool state to the reference first.
    pub align: bool,
    /// The smallest block that may flip.
    pub min_size: usize,
    /// The largest block that may flip.
    pub max_size: usize,
}

impl Default for CrossoverOptions {
    fn default() -> Self {
        Self {
            align: true,
            min_size: 1,
            max_size: 1 << 30,
        }
    }
}

/// Gauged tiles, pair partners, and the strong graph of one model.
#[derive(Clone, Debug)]
pub struct PairWorm {
    pub(super) tiles: Vec<[u32; 4]>,
    pub(super) gauge: Vec<[i8; 4]>,
    /// Up to two tiles per node, `-1` when absent.
    pub(super) mtile: Vec<[i32; 2]>,
    /// The pair partner of each node, `-1` when unpaired.
    pub(super) partner: Vec<i32>,
    /// The nodes with at least one tile, ascending.
    tiled: Vec<u32>,
    pairs: Vec<(u32, u32)>,
    strong_ptr: Vec<usize>,
    strong: Vec<u32>,
    counts: TileCounts,
}

/// The sign of `x`: `-1`, `0` or `1`.
fn sign(x: i64) -> i8 {
    match x.signum() {
        1 => 1,
        -1 => -1,
        _ => 0,
    }
}

fn check_node(n: usize, node: u32) -> Result<(), PairError> {
    if (node as usize) < n {
        Ok(())
    } else {
        Err(PairError::Node { node })
    }
}

fn build_partners(
    ising: &Ising,
    tetrahedra: &[[u32; 4]],
    pairs: &[(u32, u32)],
) -> Result<Vec<i32>, PairError> {
    let n = ising.num_nodes();
    for &node in tetrahedra.iter().flatten() {
        check_node(n, node)?;
    }
    let mut partner = vec![-1_i32; n];
    for (index, &(u, v)) in pairs.iter().enumerate() {
        check_node(n, u)?;
        check_node(n, v)?;
        match ising.coupling(u, v) {
            None => return Err(PairError::NotCoupler { index }),
            Some(j) if j > 0 => return Err(PairError::Antiferromagnetic { index }),
            Some(_) => {}
        }
        for (a, b) in [(u, v), (v, u)] {
            let slot = &mut partner[a as usize];
            if *slot >= 0 {
                return Err(PairError::Repeat { node: a });
            }
            *slot = i32::try_from(b).map_err(|_| PairError::Node { node: b })?;
        }
    }
    Ok(partner)
}

fn tile_gauge(ising: &Ising, tet: &[u32; 4]) -> Option<[i8; 4]> {
    const SIDES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut js = [0_i64; 6];
    for (k, &(a, b)) in SIDES.iter().enumerate() {
        js[k] = ising.coupling(tet[a], tet[b])?;
    }
    let g = [1, sign(js[0]), sign(js[1]), sign(js[2])];
    let ok = SIDES
        .iter()
        .zip(js)
        .all(|(&(a, b), j)| sign(j) == g[a] * g[b]);
    ok.then_some(g)
}

fn discover_tiles(ising: &Ising, tetrahedra: &[[u32; 4]]) -> (Vec<[u32; 4]>, Vec<[i8; 4]>, usize) {
    let mut tiles = Vec::new();
    let mut gauge = Vec::new();
    let mut dropped = 0;
    for tet in tetrahedra {
        if let Some(g) = tile_gauge(ising, tet) {
            gauge.push(g);
            tiles.push(*tet);
        } else {
            dropped += 1;
        }
    }
    (tiles, gauge, dropped)
}

struct Memberships {
    mtile: Vec<[i32; 2]>,
    tiled: Vec<u32>,
    spins_over_two: usize,
}

fn build_memberships(n: usize, tiles: &[[u32; 4]]) -> Result<Memberships, PairError> {
    let mut mtile = vec![[-1_i32; 2]; n];
    let mut fill = vec![0_usize; n];
    let mut spins_over_two = 0;
    for (t, tile) in tiles.iter().enumerate() {
        let t = i32::try_from(t).map_err(|_| PairError::Node { node: u32::MAX })?;
        for &u in tile {
            let u = u as usize;
            if fill[u] < 2 {
                mtile[u][fill[u]] = t;
                fill[u] += 1;
            } else {
                spins_over_two += 1;
            }
        }
    }
    let tiled = (0..n)
        .filter(|&u| mtile[u][0] >= 0)
        .map(|u| u32::try_from(u).map_err(|_| PairError::Node { node: u32::MAX }))
        .collect::<Result<_, _>>()?;
    Ok(Memberships {
        mtile,
        tiled,
        spins_over_two,
    })
}

fn build_strong_graph(ising: &Ising) -> (Vec<usize>, Vec<u32>) {
    let n = ising.num_nodes();
    let mut strong_ptr = vec![0];
    let mut strong = Vec::new();
    for u in 0..n {
        strong.extend(
            ising
                .row(u)
                .iter()
                .filter(|&&(_, j)| j.abs() >= STRONG_MILLI)
                .map(|&(v, _)| v),
        );
        strong_ptr.push(strong.len());
    }
    (strong_ptr, strong)
}

fn align_sign(s: &[i8], b: &[i8], align: bool) -> i8 {
    if !align {
        return 1;
    }
    let dot: i64 = s.iter().zip(b).map(|(&x, &y)| i64::from(x * y)).sum();
    if dot < 0 {
        -1
    } else {
        1
    }
}

fn block_delta(ising: &Ising, s: &[i8], f: &[i64], mark: &[u8], queue: &[usize]) -> i64 {
    let mut d = 0;
    for &u in queue {
        d += -2 * i64::from(s[u]) * f[u];
        for &(v, j) in ising.row(u) {
            if v as usize > u && mark[v as usize] == 1 {
                d += 4 * j * i64::from(s[u]) * i64::from(s[v as usize]);
            }
        }
    }
    d
}

impl PairWorm {
    /// Prepare the worm for `ising`.
    ///
    /// A tile is a `tetrahedra` row whose six couplers exist and whose signs
    /// equal `g_a g_b` for the gauge `g_0 = 1`, `g_k = sign(J_0k)`. Each node
    /// keeps its first two tiles. Every pair must be a coupler at or below
    /// zero, and no node may be in two pairs.
    ///
    /// # Errors
    ///
    /// [`PairError`] for a node outside the model or invalid pair metadata.
    pub fn new(
        ising: &Ising,
        tetrahedra: &[[u32; 4]],
        pairs: &[(u32, u32)],
    ) -> Result<Self, PairError> {
        let n = ising.num_nodes();
        let partner = build_partners(ising, tetrahedra, pairs)?;
        let (tiles, gauge, dropped) = discover_tiles(ising, tetrahedra);
        let mem = build_memberships(n, &tiles)?;
        let (strong_ptr, strong) = build_strong_graph(ising);
        let counts = TileCounts {
            tiles: tiles.len(),
            dropped,
            spins_over_two: mem.spins_over_two,
            pairs: pairs.len(),
        };
        Ok(Self {
            tiles,
            gauge,
            mtile: mem.mtile,
            partner,
            tiled: mem.tiled,
            pairs: pairs.to_vec(),
            strong_ptr,
            strong,
            counts,
        })
    }

    /// The kept tiles, in input order.
    #[must_use]
    pub fn tiles(&self) -> &[[u32; 4]] {
        &self.tiles
    }

    /// The gauge of each kept tile.
    #[must_use]
    pub fn gauges(&self) -> &[[i8; 4]] {
        &self.gauge
    }

    /// Up to two kept tiles per node, `-1` when absent.
    #[must_use]
    pub fn memberships(&self) -> &[[i32; 2]] {
        &self.mtile
    }

    /// What the tile preparation kept.
    #[must_use]
    pub fn counts(&self) -> TileCounts {
        self.counts
    }

    pub(super) fn charge(&self, s: &[i8], t: usize) -> i32 {
        (0..4)
            .map(|k| i32::from(self.gauge[t][k]) * i32::from(s[self.tiles[t][k] as usize]))
            .sum()
    }

    /// The charged tiles and the broken pairs of `s`. `s` must have one spin
    /// per node.
    #[must_use]
    pub fn defects(&self, s: &[i8]) -> (usize, usize) {
        let tiles = (0..self.tiles.len())
            .filter(|&t| self.charge(s, t) != 0)
            .count();
        let pairs = self
            .pairs
            .iter()
            .filter(|&&(u, v)| s[u as usize] != s[v as usize])
            .count();
        (tiles, pairs)
    }

    fn defect_tile_pass(
        &self,
        w: &mut Walk<'_>,
        opts: &WormOptions,
        budget: &mut i64,
        improved: &mut bool,
    ) -> u64 {
        let mut accepted = 0;
        for t in 0..self.tiles.len() {
            let q = self.charge(w.s, t);
            if q == 0 {
                continue;
            }
            let sg = q.signum();
            let mut cand: Vec<(u32, i64)> = (0..4)
                .filter(|&k| {
                    i32::from(self.gauge[t][k]) * i32::from(w.s[self.tiles[t][k] as usize]) == sg
                })
                .map(|k| {
                    let y = self.tiles[t][k];
                    (y, w.unit_delta(y))
                })
                .collect();
            // A stable sort, as the source's insertion sort.
            cand.sort_by_key(|&(_, d)| d);
            for &(y, _) in &cand {
                if w.try_move(y, opts.defect_depth, opts.prune, budget, improved) {
                    accepted += 1;
                    break;
                }
            }
        }
        accepted
    }

    fn broken_pair_pass(
        &self,
        w: &mut Walk<'_>,
        opts: &WormOptions,
        budget: &mut i64,
        improved: &mut bool,
    ) -> u64 {
        let mut accepted = 0;
        for &(u, v) in &self.pairs {
            if w.s[u as usize] == w.s[v as usize] {
                continue;
            }
            if w.try_move(u, opts.defect_depth, opts.prune, budget, improved)
                || w.try_move(v, opts.defect_depth, opts.prune, budget, improved)
            {
                accepted += 1;
            }
        }
        accepted
    }

    fn random_node_pass(
        &self,
        w: &mut Walk<'_>,
        order: &mut [u32],
        opts: &WormOptions,
        budget: &mut i64,
        improved: &mut bool,
    ) -> u64 {
        let mut accepted = 0;
        for i in (1..order.len()).rev() {
            // `i + 1` fits u64, and the remainder is at most `i`.
            let k = (w.draw() % (i as u64 + 1)) as usize;
            order.swap(i, k);
        }
        for &u in order.iter() {
            if w.try_move(u, opts.random_depth, opts.prune, budget, improved) {
                accepted += 1;
            }
        }
        accepted
    }

    /// Pair-aware worm descent of `s` in place, seeded with `seed`. Returns
    /// the number of accepted worms.
    ///
    /// Each sweep runs a defect pass, one worm attempt from each corner of
    /// every charged tile (cheapest unit change first) and from both ends of
    /// every broken pair, and then, with `random_pass`, a pass from every
    /// tiled node in shuffled order.
    ///
    /// # Errors
    ///
    /// [`DescentError::Length`] or [`DescentError::Value`] when `s` does not
    /// fit the model.
    pub fn descend(
        &self,
        ising: &Ising,
        s: &mut [i8],
        opts: &WormOptions,
        seed: u64,
    ) -> Result<u64, DescentError> {
        check(ising, s)?;
        let mut w = Walk::new(self, ising, s, opts, seed);
        let mut accepted = 0;
        let mut budget = opts.zero_budget;
        let mut order = self.tiled.clone();
        for _ in 0..opts.max_sweeps {
            let mut improved = false;
            accepted += self.defect_tile_pass(&mut w, opts, &mut budget, &mut improved);
            accepted += self.broken_pair_pass(&mut w, opts, &mut budget, &mut improved);
            if opts.random_pass {
                accepted +=
                    self.random_node_pass(&mut w, &mut order, opts, &mut budget, &mut improved);
            }
            if !improved && opts.temp <= 0.0 {
                break;
            }
        }
        Ok(accepted)
    }

    fn collect_block(&self, root: usize, diff: &[bool], mark: &mut [u8], queue: &mut Vec<usize>) {
        queue.clear();
        queue.push(root);
        mark[root] = 1;
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &v in &self.strong[self.strong_ptr[u]..self.strong_ptr[u + 1]] {
                let v = v as usize;
                if diff[v] && mark[v] == 0 {
                    mark[v] = 1;
                    queue.push(v);
                }
            }
        }
    }

    /// Flip into `s` every block on which a pool state differs from it, when
    /// the exact energy change of the block flip is negative. Returns the
    /// number of blocks flipped.
    ///
    /// Blocks are the connected components of the difference set over the
    /// strong couplers, so a block carries whole tiles and pairs. With
    /// `align`, each pool state is first negated when that brings it closer
    /// to `s`.
    ///
    /// # Errors
    ///
    /// [`DescentError::Length`] or [`DescentError::Value`] when `s` or a pool
    /// state does not fit the model.
    pub fn crossover(
        &self,
        ising: &Ising,
        s: &mut [i8],
        pool: &[Vec<i8>],
        opts: &CrossoverOptions,
    ) -> Result<u64, DescentError> {
        check(ising, s)?;
        for b in pool {
            check(ising, b)?;
        }
        let n = ising.num_nodes();
        let mut f: Vec<i64> = (0..n).map(|i| ising.field(s, i)).collect();
        let mut diff = vec![false; n];
        // 0 unseen, 1 in the current block, 2 finished.
        let mut mark = vec![0_u8; n];
        let mut queue: Vec<usize> = Vec::with_capacity(n);
        let mut flipped = 0;
        for b in pool {
            let sign = align_sign(s, b, opts.align);
            for i in 0..n {
                diff[i] = s[i] != sign * b[i];
                mark[i] = 0;
            }
            for root in 0..n {
                if !diff[root] || mark[root] != 0 {
                    continue;
                }
                self.collect_block(root, &diff, &mut mark, &mut queue);
                if queue.len() >= opts.min_size
                    && queue.len() <= opts.max_size
                    && block_delta(ising, s, &f, &mark, &queue) < 0
                {
                    for &u in &queue {
                        flip(ising, s, &mut f, u);
                    }
                    flipped += 1;
                }
                for &u in &queue {
                    mark[u] = 2;
                }
            }
        }
        Ok(flipped)
    }
}

/// Check that `s` has one `±1` spin per node of `ising`.
pub(super) fn check(ising: &Ising, s: &[i8]) -> Result<(), DescentError> {
    if s.len() != ising.num_nodes() {
        return Err(DescentError::Length);
    }
    match s.iter().position(|&x| x != 1 && x != -1) {
        Some(node) => Err(DescentError::Value { node }),
        None => Ok(()),
    }
}

/// Flip node `u` and update the local fields of its neighbours.
pub(super) fn flip(ising: &Ising, s: &mut [i8], f: &mut [i64], u: usize) {
    let old = i64::from(s[u]);
    s[u] = -s[u];
    for &(v, j) in ising.row(u) {
        f[v as usize] -= 2 * j * old;
    }
}
