//! One worm run: the clock, the run arguments, and the source's `ctx_t` with
//! its worm walk.

use std::time::Instant;

use quip_solver_core::CancelToken;

use super::super::greedy::Ising;
use super::tables::TileTables;
use super::WormStats;

/// The xorshift64 state for a zero seed.
const ZERO_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// The clock of one worm run, read once per block of 64 worms.
#[derive(Clone, Copy, Debug)]
pub(super) enum Pace {
    /// The elapsed fraction of `budget` seconds since `started`.
    Wall { started: Instant, budget: f64 },
    /// Block `next` of `blocks`, in the source's `frac = i / blocks`.
    Ticks { blocks: u64, next: u64 },
}

impl Pace {
    pub(super) fn wall(budget: f64) -> Self {
        Self::Wall {
            started: Instant::now(),
            budget,
        }
    }

    pub(super) fn ticks(blocks: u64) -> Self {
        Self::Ticks { blocks, next: 0 }
    }

    /// The elapsed fraction of the run. The run stops at 1 and above.
    pub(super) fn frac(&mut self) -> f64 {
        match self {
            Self::Wall { started, budget } => {
                if *budget > 0.0 {
                    started.elapsed().as_secs_f64() / *budget
                } else {
                    f64::INFINITY
                }
            }
            Self::Ticks { blocks, next } => {
                let frac = if *blocks == 0 {
                    f64::INFINITY
                } else {
                    *next as f64 / *blocks as f64
                };
                *next += 1;
                frac
            }
        }
    }
}

/// The `worm_run` arguments that the schedule varies.
#[derive(Clone, Copy, Debug)]
pub(super) struct RunSpec {
    pub(super) beta0: f64,
    pub(super) beta1: f64,
    pub(super) guide: f64,
    pub(super) p_cross: f64,
    pub(super) max_len: usize,
    pub(super) zero_budget: i64,
    pub(super) free_every: u64,
    pub(super) pair_walk: bool,
    pub(super) sweep_all: bool,
}

/// The state a worm run starts from, with its energy, the run seed, and the
/// cancel token.
#[derive(Clone, Copy)]
pub(super) struct Start<'a> {
    pub(super) state: &'a [i8],
    pub(super) energy: i64,
    pub(super) seed: u64,
    pub(super) cancel: Option<(&'a CancelToken, Option<u64>)>,
}

/// The result of one worm run.
pub(super) struct RunOut {
    pub(super) last: Vec<i8>,
    pub(super) last_energy: i64,
    pub(super) best: Vec<i8>,
    pub(super) best_energy: i64,
    pub(super) stats: WormStats,
}

/// The inverse temperature schedule of one run: geometric from `beta0` to
/// `beta1`, or zero temperature when `beta0` is not positive.
#[derive(Clone, Copy)]
pub(super) struct Temp {
    pub(super) zero_t: bool,
    beta0: f64,
    lratio: f64,
}

impl Temp {
    pub(super) fn new(spec: &RunSpec) -> Self {
        let zero_t = spec.beta0 <= 0.0;
        Self {
            zero_t,
            beta0: spec.beta0,
            lratio: if zero_t {
                0.0
            } else {
                (spec.beta1 / spec.beta0).ln()
            },
        }
    }

    /// The inverse temperature before the first block.
    pub(super) fn first(self) -> f64 {
        if self.zero_t {
            0.0
        } else {
            self.beta0
        }
    }

    /// The inverse temperature at `frac` of the run, or `beta` unchanged at
    /// zero temperature.
    pub(super) fn at(self, frac: f64, beta: f64) -> f64 {
        if self.zero_t {
            beta
        } else {
            self.beta0 * (self.lratio * frac).exp()
        }
    }
}

/// The corners of a tile that lower its energy, with the lowest flip delta.
struct Picks {
    pick: usize,
    dpick: i64,
    dk: [i64; 4],
    cand: [bool; 4],
    ncand: usize,
}

/// The source's `ctx_t`: the state of one worm run.
pub(super) struct Ctx<'a> {
    ising: &'a Ising,
    tt: &'a TileTables,
    pair_walk: bool,
    pub(super) s: Vec<i8>,
    /// Local fields `h_i + sum_j J_ij s_j`.
    f: Vec<i64>,
    pub(super) path: Vec<u32>,
    /// Pairs of (tile, entering spin).
    stack: Vec<u32>,
    stack_cap: usize,
    max_len: usize,
    rng: u64,
}

impl<'a> Ctx<'a> {
    /// The context of a run of `spec` from `s0` with `seed`.
    pub(super) fn new(
        ising: &'a Ising,
        tt: &'a TileTables,
        spec: &RunSpec,
        s0: &[i8],
        seed: u64,
    ) -> Self {
        let n = ising.num_nodes();
        Self {
            ising,
            tt,
            pair_walk: spec.pair_walk,
            s: s0.to_vec(),
            f: (0..n).map(|i| ising.field(s0, i)).collect(),
            path: Vec::with_capacity(spec.max_len + 2),
            stack: Vec::with_capacity(8 * spec.max_len + 64),
            stack_cap: 8 * spec.max_len + 64,
            max_len: spec.max_len,
            rng: if seed == 0 { ZERO_SEED } else { seed },
        }
    }
}

impl Ctx<'_> {
    /// The source's xorshift64.
    pub(super) fn xs64(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    /// A 53-bit uniform draw in [0, 1).
    fn unif(&mut self) -> f64 {
        (self.xs64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn flip_spin(&mut self, u: u32) {
        let old = i64::from(self.s[u as usize]);
        self.s[u as usize] = -self.s[u as usize];
        for &(v, j) in self.ising.row(u as usize) {
            self.f[v as usize] -= 2 * j * old;
        }
    }

    /// Undo the flips of the path, last first.
    pub(super) fn undo(&mut self) {
        for i in (0..self.path.len()).rev() {
            self.flip_spin(self.path[i]);
        }
    }

    /// Whether a closed worm with change `cum` is kept at `beta`. A zero
    /// change at zero temperature spends its length from `budget`.
    pub(super) fn keep(&mut self, cum: i64, temp: Temp, beta: f64, budget: &mut i64) -> bool {
        if cum < 0 {
            return true;
        }
        if cum == 0 {
            let len = self.path.len() as i64;
            let keep = !temp.zero_t || *budget >= len;
            if keep && temp.zero_t {
                *budget -= len;
            }
            return keep;
        }
        !temp.zero_t && self.unif() < (-beta * cum as f64).exp()
    }

    /// One Metropolis sweep over `spins` at `beta`. Returns the energy change
    /// and the count of flips.
    pub(super) fn sweep(&mut self, spins: &[u32], zero_t: bool, beta: f64) -> (i64, u64) {
        let mut de = 0_i64;
        let mut flips = 0_u64;
        for &u in spins {
            let d = -2 * i64::from(self.s[u as usize]) * self.f[u as usize];
            if d < 0 || (d > 0 && !zero_t && self.unif() < (-beta * d as f64).exp()) {
                self.flip_spin(u);
                de += d;
                flips += 1;
            }
        }
        (de, flips)
    }

    fn tile_state(&self, t: usize) -> usize {
        self.tt.tiles[t]
            .iter()
            .enumerate()
            .filter(|&(_, &u)| self.s[u as usize] > 0)
            .fold(0, |idx, (k, _)| idx | 1 << k)
    }

    /// The rigid partner of `y` in the walk, if the walk flips pairs.
    fn partner(&self, y: u32) -> Option<u32> {
        if self.pair_walk {
            u32::try_from(self.tt.partner[y as usize]).ok()
        } else {
            None
        }
    }

    /// Push the other tiles of spin `y` (not `from`). `false` when the stack
    /// is full.
    fn push_tiles(&mut self, y: u32, from: Option<u32>) -> bool {
        let (lo, hi) = (self.tt.st_ptr[y as usize], self.tt.st_ptr[y as usize + 1]);
        for p in lo..hi {
            let t = self.tt.st_idx[p];
            if Some(t) == from {
                continue;
            }
            if self.stack.len() + 2 > self.stack_cap {
                return false;
            }
            self.stack.push(t);
            self.stack.push(y);
        }
        true
    }

    /// The flip delta of `y` together with its rigid partner, when it has one.
    fn unit_delta(&self, y: u32) -> i64 {
        let yi = y as usize;
        let mut d = -2 * i64::from(self.s[yi]) * self.f[yi];
        if let Some(p) = self.partner(y) {
            let pi = p as usize;
            d += -2 * i64::from(self.s[pi]) * self.f[pi]
                + 4 * self.tt.partner_j[yi] * i64::from(self.s[yi]) * i64::from(self.s[pi]);
        }
        d
    }

    /// Flip `y` and its partner, record them on the path, and push their
    /// other tiles. `false` when the stack filled.
    fn flip_unit(&mut self, y: u32, from: Option<u32>, cum: &mut i64) -> bool {
        *cum += -2 * i64::from(self.s[y as usize]) * self.f[y as usize];
        self.flip_spin(y);
        self.path.push(y);
        let mut ok = self.push_tiles(y, from);
        if let Some(p) = self.partner(y) {
            *cum += -2 * i64::from(self.s[p as usize]) * self.f[p as usize];
            self.flip_spin(p);
            self.path.push(p);
            ok = ok && self.push_tiles(p, None);
        }
        ok
    }

    /// The corners of tile `t` in state `idx`, other than `enter`, whose flip
    /// lowers the tile, with the lowest flip delta. Ties break uniformly.
    fn pick_corner(&mut self, t: usize, idx: usize, enter: u32) -> Option<Picks> {
        let corner = self.tt.tiles[t];
        let row = self.tt.etab[t];
        let mut pick: Option<usize> = None;
        let mut dpick = 0_i64;
        let mut ties = 0_u64;
        let mut dk = [0_i64; 4];
        let mut cand = [false; 4];
        let mut ncand = 0;
        for k in 0..4 {
            let y = corner[k];
            if y == enter || row[idx ^ (1 << k)] >= row[idx] {
                continue;
            }
            ncand += 1;
            cand[k] = true;
            let d = self.unit_delta(y);
            dk[k] = d;
            if pick.is_none() || d < dpick {
                pick = Some(k);
                dpick = d;
                ties = 1;
            } else if d == dpick {
                ties += 1;
                if self.xs64().is_multiple_of(ties) {
                    pick = Some(k);
                }
            }
        }
        pick.map(|pick| Picks {
            pick,
            dpick,
            dk,
            cand,
            ncand,
        })
    }

    /// Redraw the corner of `picks` with Boltzmann weights at `beta_leg`
    /// when more than one corner is a candidate.
    fn guide(&mut self, picks: &Picks, beta_leg: f64) -> usize {
        if beta_leg <= 0.0 || picks.ncand <= 1 {
            return picks.pick;
        }
        let mut w = [0.0_f64; 4];
        let mut tot = 0.0;
        for (k, weight) in w.iter_mut().enumerate() {
            if picks.cand[k] {
                *weight = (-beta_leg * (picks.dk[k] - picks.dpick) as f64).exp();
                tot += *weight;
            }
        }
        let mut r = self.unif() * tot;
        for (k, &weight) in w.iter().enumerate() {
            if picks.cand[k] {
                r -= weight;
                if r <= 0.0 {
                    return k;
                }
            }
        }
        picks.pick
    }
}

/// One excited tile visit during a worm leg.
struct TileHit {
    t: usize,
    idx: usize,
    enter: u32,
}

impl Ctx<'_> {
    /// No corner of tile `t` lowers it: the leg ends here and the excitation
    /// stays, or a rigid tile is crossed by flipping its three other corners
    /// with probability `p_cross`. `false` when the stack filled.
    fn cross(&mut self, hit: TileHit, p_cross: f64, crossed: &mut u64, cum: &mut i64) -> bool {
        let corner = self.tt.tiles[hit.t];
        let row = self.tt.etab[hit.t];
        let Some(ek) = corner.iter().position(|&u| u == hit.enter) else {
            return true;
        };
        let reach = hit.idx ^ (15 & !(1 << ek));
        if p_cross <= 0.0 || row[reach] != 0 || self.unif() >= p_cross {
            return true;
        }
        *crossed += 1;
        for (k, &u) in corner.iter().enumerate() {
            if k != ek && !self.flip_unit(u, Some(hit.t as u32), cum) {
                return false;
            }
        }
        true
    }

    /// One worm from `seed`. Returns the exact energy change and whether the
    /// worm closed. The path holds the flips, for the caller to undo.
    pub(super) fn worm(
        &mut self,
        seed: &[u32],
        beta_leg: f64,
        p_cross: f64,
        crossed: &mut u64,
    ) -> (i64, bool) {
        let mut cum = 0_i64;
        self.path.clear();
        self.stack.clear();
        for &u in seed {
            if !self.flip_unit(u, None, &mut cum) {
                return (cum, false);
            }
        }
        while let Some(enter) = self.stack.pop() {
            let Some(t) = self.stack.pop() else { break };
            let t = t as usize;
            let idx = self.tile_state(t);
            if self.tt.etab[t][idx] == 0 {
                continue;
            }
            if self.path.len() + 8 >= self.max_len {
                return (cum, false);
            }
            let closed = match self.pick_corner(t, idx, enter) {
                None => self.cross(TileHit { t, idx, enter }, p_cross, crossed, &mut cum),
                Some(picks) => {
                    let pick = self.guide(&picks, beta_leg);
                    let y = self.tt.tiles[t][pick];
                    self.flip_unit(y, Some(t as u32), &mut cum)
                }
            };
            if !closed {
                return (cum, false);
            }
        }
        (cum, true)
    }
}
