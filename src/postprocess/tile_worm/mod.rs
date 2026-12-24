//! Tile worm anneal for charged ice and field-biased ice, and the two
//! selected postprocess policies built on it.
//!
//! Port of `worm_run` of `icetiles.c`, the tile tables of `icetiles.py`, and
//! `parse` and `run` of `method.py`, from the research directory
//! `new-pow/postprocess/optimizers/ice-tiles`.
//!
//! A tile is a four-spin set with a 16-entry energy table over its local
//! state. A tile is excited when its table value is above its minimum. A worm
//! flips a seed set, then repairs every excited tile that a flip touched, one
//! corner flip at a time, until no touched tile is excited or a tile has no
//! fix. The worm is kept when its exact energy change is negative, or zero
//! within the zero-move flip budget at zero temperature, or when a Metropolis
//! draw accepts it. Every `fe` worms the free spins get one sweep.
//!
//! The kernel checks the clock once every 64 worms, at the start of each
//! block, and sets the inverse temperature from the elapsed fraction of the
//! run budget. [`Pace`] stands in for that clock. Under [`Work::Budget`] the
//! pace is the wall clock of the calling thread, so the result depends on the
//! host and the load. Under [`Work::Fixed`] the pace is a count of 64-worm
//! blocks, and the result depends only on the inputs and the seed. Seeding,
//! draw order, and tie order follow the source, so a fixed-work run replays
//! the research code run with the same count of blocks.
mod spec;
mod tables;
mod walk;

use std::time::Instant;

use quip_solver_core::CancelToken;

use super::greedy::{DescentError, Greedy, Ising};
use walk::{Ctx, Pace, RunOut, RunSpec, Start, Temp};

pub use spec::{Method, Policy, SpecError, TileSpec};
pub use tables::{TileCounts, TileError, TileTables};

/// The CPU budget the target manifests declare for the selected cells, in
/// seconds.
pub const TILE_BUDGET_SECONDS: f64 = 0.25;

/// The pinned option string of the charged-ice cell.
pub const CHARGE_SPEC: &str = "anneal:sa=1,b0=2,len=64,fe=16,nat48=1";

/// The pinned option string of the field-ice cells.
pub const FIELD_SPEC: &str = "anneal:b0=2,nat48=1";

/// The charged-ice policy.
pub const CHARGE_POLICY: Policy = Policy {
    id: "ice-tiles-charge/1",
    spec: CHARGE_SPEC,
    budget_seconds: TILE_BUDGET_SECONDS,
};

/// The field-ice policy.
pub const FIELD_POLICY: Policy = Policy {
    id: "ice-tiles-field/1",
    spec: FIELD_SPEC,
    budget_seconds: TILE_BUDGET_SECONDS,
};

/// A coupler outside every tile at or above this magnitude is a pair seed.
pub const STRONG_PAIR_MIN: i64 = 400;

/// Worms between two clock reads.
const BLOCK: u64 = 64;

/// The source skips a tail shorter than this, in seconds.
const TAIL_MIN_SECONDS: f64 = 0.002;

/// Whether the token abandons the watermark.
fn is_cancelled(cancel: Option<(&CancelToken, Option<u64>)>) -> bool {
    cancel.is_some_and(|(token, mark)| token.is_cancelled(mark))
}

/// What one worm run did, as the source's `stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WormStats {
    /// Worms tried.
    pub worms: u64,
    /// Worms kept.
    pub accepted: u64,
    /// Worms kept with a strictly negative change.
    pub improved: u64,
    /// Worms that never closed.
    pub failed: u64,
    /// Rigid tiles crossed.
    pub crossed: u64,
    /// Free-spin flips.
    pub free_flips: u64,
}

/// The current energy of a run, and its lowest state so far.
struct Track {
    energy: i64,
    best_energy: i64,
    best: Vec<i8>,
}

impl Track {
    /// Keep `state` when the current energy is below the best.
    fn note(&mut self, state: &[i8]) {
        if self.energy < self.best_energy {
            self.best_energy = self.energy;
            self.best.copy_from_slice(state);
        }
    }
}

/// The prepared worm of one model: tile tables, seeds, and the schedule
/// scale of the research `Prepared`.
#[derive(Clone, Debug)]
pub struct TileWorm {
    spec: TileSpec,
    tt: TileTables,
    seeds: Vec<Vec<u32>>,
    b_lo: f64,
    b_hi: f64,
}

impl TileWorm {
    /// Prepare the worm for `ising` with the tiles `tetrahedra`.
    ///
    /// # Errors
    ///
    /// [`TileError`] for invalid tile metadata, no tile, or a model with no
    /// nonzero coefficient.
    pub fn new(ising: &Ising, tetrahedra: &[[u32; 4]], spec: &TileSpec) -> Result<Self, TileError> {
        let tt = TileTables::new(ising, tetrahedra)?;
        let seeds = tt.seeds(spec.tiles, spec.pairs, spec.tile_weight);
        if seeds.is_empty() {
            return Err(TileError::NoTiles);
        }
        let w = ising.weakest().ok_or(TileError::NoScale)? as f64;
        Ok(Self {
            spec: *spec,
            tt,
            seeds,
            b_lo: spec.b0 * 2.0_f64.ln() / (2.0 * w),
            b_hi: spec.b1 * 1000.0_f64.ln() / (2.0 * w),
        })
    }

    /// The option set.
    #[must_use]
    pub fn spec(&self) -> &TileSpec {
        &self.spec
    }

    /// The tile tables.
    #[must_use]
    pub fn tables(&self) -> &TileTables {
        &self.tt
    }

    /// The schedule ends `(b_lo, b_hi)`.
    #[must_use]
    pub fn betas(&self) -> (f64, f64) {
        (self.b_lo, self.b_hi)
    }

    /// One worm run from `start`, the source's `worm_run`. It stops when
    /// `pace` reaches 1.
    fn run(
        &self,
        ising: &Ising,
        start: Start<'_>,
        pace: &mut Pace,
        spec: &RunSpec,
    ) -> Result<RunOut, DescentError> {
        let mut c = Ctx::new(ising, &self.tt, spec, start.state, start.seed);
        let sweep = if spec.sweep_all {
            &self.tt.all
        } else {
            &self.tt.free
        };
        let mut track = Track {
            energy: start.energy,
            best_energy: start.energy,
            best: start.state.to_vec(),
        };
        let temp = Temp::new(spec);
        let mut beta = temp.first();
        let mut budget = spec.zero_budget;
        let mut crossed = 0_u64;
        let mut stats = WormStats::default();
        let mut w = 0_u64;
        loop {
            if w.is_multiple_of(BLOCK) {
                if is_cancelled(start.cancel) {
                    return Err(DescentError::Cancelled);
                }
                let frac = pace.frac();
                if frac >= 1.0 {
                    break;
                }
                beta = temp.at(frac, beta);
            }
            let k = (c.xs64() % self.seeds.len() as u64) as usize;
            let beta_leg = if temp.zero_t { 0.0 } else { spec.guide * beta };
            let (cum, closed) = c.worm(&self.seeds[k], beta_leg, spec.p_cross, &mut crossed);
            stats.worms += 1;
            if closed && c.keep(cum, temp, beta, &mut budget) {
                stats.accepted += 1;
                stats.improved += u64::from(cum < 0);
                track.energy += cum;
                track.note(&c.s);
            } else {
                stats.failed += u64::from(!closed);
                c.undo();
            }
            if spec.free_every > 0 && !sweep.is_empty() && w.is_multiple_of(spec.free_every) {
                let (de, flips) = c.sweep(sweep, temp.zero_t, beta);
                track.energy += de;
                stats.free_flips += flips;
                track.note(&c.s);
            }
            w += 1;
        }
        stats.crossed += crossed;
        Ok(RunOut {
            last: c.s,
            last_energy: track.energy,
            best: track.best,
            best_energy: track.best_energy,
            stats,
        })
    }
}

/// How much work the schedule does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Work {
    /// Run against `seconds` of elapsed time on the calling thread, as the
    /// research ran against process CPU time on one core. The clock decides
    /// how many worms run and where the schedule stands, so the result
    /// depends on the host and its load.
    Budget {
        /// The declared budget in seconds.
        seconds: f64,
    },
    /// Run each visited read with a main run of `run_blocks` blocks of 64
    /// worms, then a zero-temperature tail of `tail_blocks` blocks (none
    /// when zero). The result depends only on the inputs and the seed.
    Fixed {
        /// Blocks of the main run.
        run_blocks: u64,
        /// Blocks of the tail. The `desc` method has no tail.
        tail_blocks: u64,
    },
}

/// What a schedule did, for the job log.
#[derive(Clone, Debug, PartialEq)]
pub struct TileReport {
    /// The work mode of this run.
    pub work: Work,
    /// The reads visited.
    pub reads_used: usize,
    /// The input positions of the visited reads, in visit order.
    pub visited: Vec<usize>,
    /// The lowest energy of the supplied reads, after the first descent when
    /// `nat48` is set.
    pub start_energy: i64,
    /// The worm run of the returned read.
    pub stats: WormStats,
    /// The improving worms of the tail of the returned read, when it had one.
    pub tail_improved: Option<u64>,
    /// The energy the final descent took off the worm's best state.
    pub polish: i64,
    /// The final energy, rescored from the model.
    pub energy: i64,
    /// The measured time of the whole schedule, in seconds.
    pub elapsed_seconds: f64,
}

/// The result of a schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct TileOutcome {
    /// The final state.
    pub state: Vec<i8>,
    /// The descended states: every supplied read in input order with `nat48`,
    /// else the visited reads in visit order.
    pub pool: Vec<Vec<i8>>,
    /// What the schedule did.
    pub report: TileReport,
}

/// The lowest descended read so far.
struct BestRead {
    energy: i64,
    state: Vec<i8>,
    stats: WormStats,
    tail_improved: Option<u64>,
    polish: i64,
}

/// The supplied reads, descended first with `nat48`, with their energies and
/// their positions lowest first.
struct Ranked {
    states: Vec<Vec<i8>>,
    energies: Vec<i64>,
    order: Vec<usize>,
}

/// The fixed parts of one schedule.
struct Schedule<'a> {
    greedy: &'a Greedy,
    worm: &'a TileWorm,
    seed: u64,
    work: Work,
    cancel: Option<(&'a CancelToken, Option<u64>)>,
    started: Instant,
    /// The budget share of each read, in seconds, under [`Work::Budget`].
    per: f64,
    /// The zero-temperature run.
    zero: RunSpec,
}

/// The aggregated results of running the selected reads.
struct ReadBatch {
    best: BestRead,
    visited: Vec<usize>,
    descended: Vec<Vec<i8>>,
}

impl<'a> Schedule<'a> {
    /// Build a schedule context for `n_reads` selected reads.
    fn new(
        greedy: &'a Greedy,
        worm: &'a TileWorm,
        seed: u64,
        work: Work,
        cancel: Option<(&'a CancelToken, Option<u64>)>,
        n_reads: usize,
    ) -> Self {
        let spec = &worm.spec;
        let n = i64::try_from(greedy.ising().num_nodes()).unwrap_or(i64::MAX);
        Self {
            greedy,
            worm,
            seed,
            work,
            cancel,
            started: Instant::now(),
            per: match work {
                Work::Budget { seconds } => seconds / n_reads as f64,
                Work::Fixed { .. } => 0.0,
            },
            zero: RunSpec {
                beta0: 0.0,
                beta1: 0.0,
                guide: 1.0,
                p_cross: spec.cross,
                max_len: spec.len,
                zero_budget: 4 * n,
                free_every: spec.free_every,
                pair_walk: spec.pair_walk,
                sweep_all: spec.sweep_all,
            },
        }
    }

    /// The seconds since the schedule started.
    fn used(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// Descend every read when `nat48` is set, then score and rank them.
    fn rank(&self, reads: &[Vec<i8>]) -> Result<Ranked, DescentError> {
        let ising = self.greedy.ising();
        let mut states = reads.to_vec();
        if self.worm.spec.nat48 {
            for s in &mut states {
                self.greedy.descend(s, self.cancel)?;
            }
        }
        let energies: Vec<i64> = states.iter().map(|s| ising.energy(s)).collect();
        let mut order: Vec<usize> = (0..states.len()).collect();
        order.sort_by_key(|&r| energies[r]);
        Ok(Ranked {
            states,
            energies,
            order,
        })
    }

    /// The descended start of read `i` and its energy.
    fn descended(&self, ranked: &Ranked, i: usize) -> Result<(Vec<i8>, i64), DescentError> {
        let mut s1 = ranked.states[i].clone();
        if self.worm.spec.nat48 {
            return Ok((s1, ranked.energies[i]));
        }
        self.greedy.descend(&mut s1, self.cancel)?;
        let e1 = self.greedy.ising().energy(&s1);
        Ok((s1, e1))
    }

    /// The clock and the arguments of the main run, with `left` seconds of
    /// the read's share.
    fn main_run(&self, left: f64) -> (Pace, RunSpec) {
        let worm = self.worm;
        let anneal = RunSpec {
            beta0: worm.b_lo,
            beta1: worm.b_hi,
            guide: worm.spec.guide,
            zero_budget: 0,
            ..self.zero
        };
        match (worm.spec.method, self.work) {
            (Method::Anneal, Work::Budget { .. }) => {
                (Pace::wall(worm.spec.frac * left.max(0.0)), anneal)
            }
            (Method::Anneal, Work::Fixed { run_blocks, .. }) => (Pace::ticks(run_blocks), anneal),
            (Method::Descent, Work::Budget { .. }) => (Pace::wall(left.max(0.0)), self.zero),
            (Method::Descent, Work::Fixed { run_blocks, .. }) => {
                (Pace::ticks(run_blocks), self.zero)
            }
        }
    }

    /// The clock of the zero-temperature tail of read `r`, when it has one.
    fn tail_pace(&self, r: usize) -> Option<Pace> {
        if self.worm.spec.method != Method::Anneal {
            return None;
        }
        match self.work {
            Work::Budget { .. } => {
                let tail = self.per * (r + 1) as f64 - self.used();
                (tail > TAIL_MIN_SECONDS).then(|| Pace::wall(tail))
            }
            Work::Fixed { tail_blocks, .. } => (tail_blocks > 0).then(|| Pace::ticks(tail_blocks)),
        }
    }

    /// The main run, the tail, and the final descent of read `r` from `s1`.
    fn run_read(&self, r: usize, s1: &[i8], e1: i64, left: f64) -> Result<BestRead, DescentError> {
        let ising = self.greedy.ising();
        let (mut main_pace, main_spec) = self.main_run(left);
        let start = Start {
            state: s1,
            energy: e1,
            seed: self.seed.wrapping_add(r as u64),
            cancel: self.cancel,
        };
        let run = self.worm.run(ising, start, &mut main_pace, &main_spec)?;
        let (mut e_r, mut sb_r) = (run.best_energy, run.best);
        let mut tail_improved = None;
        if let Some(mut pace) = self.tail_pace(r) {
            let start = Start {
                state: &run.last,
                energy: run.last_energy,
                seed: self.seed.wrapping_add(1000 + r as u64),
                cancel: self.cancel,
            };
            let tail = self.worm.run(ising, start, &mut pace, &self.zero)?;
            tail_improved = Some(tail.stats.improved);
            if tail.best_energy < e_r {
                e_r = tail.best_energy;
                sb_r = tail.best;
            }
        }
        self.greedy.descend(&mut sb_r, self.cancel)?;
        let e_p = ising.energy(&sb_r);
        Ok(BestRead {
            energy: e_p,
            state: sb_r,
            stats: run.stats,
            tail_improved,
            polish: e_r - e_p,
        })
    }

    /// Run up to `n_reads` ranked reads within the budget and return the best.
    fn run_batch(&self, ranked: &Ranked, n_reads: usize) -> Result<ReadBatch, DescentError> {
        let mut best: Option<BestRead> = None;
        let mut visited = Vec::new();
        let mut descended = Vec::new();
        for (r, &i) in ranked.order.iter().take(n_reads).enumerate() {
            let (s1, e1) = self.descended(ranked, i)?;
            let left = self.per * (r + 1) as f64 - self.used();
            if matches!(self.work, Work::Budget { .. }) && r > 0 && left <= 0.0 {
                break;
            }
            if is_cancelled(self.cancel) {
                return Err(DescentError::Cancelled);
            }
            visited.push(i);
            let read = self.run_read(r, &s1, e1, left)?;
            if !self.worm.spec.nat48 {
                descended.push(s1);
            }
            if best.as_ref().is_none_or(|b| read.energy < b.energy) {
                best = Some(read);
            }
        }
        let best = best.ok_or(DescentError::Empty)?;
        Ok(ReadBatch {
            best,
            visited,
            descended,
        })
    }
}

/// The research `run` of `method.py`.
///
/// With `nat48` every read is descended first. The lowest reads (one by
/// default) then share the budget: each gets natural-move descent, a worm run
/// (an anneal and a zero-temperature tail, or a descent), and a final
/// descent. The lowest final state is the result. Under [`Work::Budget`]
/// the descent time counts against the budget, as in the source.
///
/// # Errors
///
/// [`DescentError::Empty`] for no reads, [`DescentError::Length`] or
/// [`DescentError::Value`] for a read that does not fit the model, and
/// [`DescentError::Cancelled`] when the token abandons the watermark.
pub fn schedule_tiles(
    greedy: &Greedy,
    worm: &TileWorm,
    reads: &[Vec<i8>],
    seed: u64,
    work: Work,
    cancel: Option<(&CancelToken, Option<u64>)>,
) -> Result<TileOutcome, DescentError> {
    if reads.is_empty() {
        return Err(DescentError::Empty);
    }
    for read in reads {
        greedy.check(read)?;
    }
    let n_reads = worm.spec.reads.clamp(1, reads.len());
    let sched = Schedule::new(greedy, worm, seed, work, cancel, n_reads);
    let ranked = sched.rank(reads)?;
    let batch = sched.run_batch(&ranked, n_reads)?;
    let start_energy = ranked.order.first().map_or(0, |&r| ranked.energies[r]);
    let report = TileReport {
        work,
        reads_used: batch.visited.len(),
        visited: batch.visited,
        start_energy,
        stats: batch.best.stats,
        tail_improved: batch.best.tail_improved,
        polish: batch.best.polish,
        energy: greedy.ising().energy(&batch.best.state),
        elapsed_seconds: sched.used(),
    };
    Ok(TileOutcome {
        state: batch.best.state,
        pool: if worm.spec.nat48 {
            ranked.states
        } else {
            batch.descended
        },
        report,
    })
}
