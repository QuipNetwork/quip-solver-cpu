//! The `pw` postprocess schedule: read visits, crossover, and anneal-quench.

use std::time::Instant;

use quip_solver_core::CancelToken;

use super::{check, CrossoverOptions, PairWorm, WormOptions, PW_BUDGET_SECONDS, PW_POLICY};
use crate::postprocess::greedy::{DescentError, Greedy};

/// How much work the schedule does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    /// Run against [`PW_BUDGET_SECONDS`] of elapsed time on the calling
    /// thread, as the research ran against process CPU time on one core. The
    /// clock decides the read and anneal counts, so the result depends on the
    /// host and its load.
    Budget,
    /// Visit at most `reads` reads (always at least one), then run exactly
    /// `anneal_cycles` anneal-quench cycles. The result depends only on the
    /// inputs and the seed.
    Fixed {
        /// The most reads to visit.
        reads: usize,
        /// The anneal-quench cycles to run.
        anneal_cycles: u64,
    },
}

/// What a schedule did, for the job log.
#[derive(Clone, Debug, PartialEq)]
pub struct PwReport {
    /// [`PW_POLICY`].
    pub policy: &'static str,
    /// The declared budget, [`PW_BUDGET_SECONDS`], whatever the work mode.
    pub budget_seconds: f64,
    /// The work mode of this run.
    pub work: Work,
    /// The reads visited.
    pub reads_used: usize,
    /// The input positions of the visited reads, in visit order.
    pub visited: Vec<usize>,
    /// The measured time of each visited read, in seconds.
    pub read_seconds: Vec<f64>,
    /// The crossover blocks flipped, over every round.
    pub crossover_blocks: u64,
    /// The crossover rounds that flipped a block.
    pub crossover_rounds: u64,
    /// The best pool energy before crossover.
    pub pre_crossover: i64,
    /// The energy after crossover, before the anneal tail.
    pub pre_anneal: i64,
    /// The anneal-quench cycles run.
    pub anneal_cycles: u64,
    /// The final energy, rescored from the model.
    pub energy: i64,
    /// The measured time of the whole schedule, in seconds.
    pub elapsed_seconds: f64,
}

/// The result of a schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct PwOutcome {
    /// The final state.
    pub state: Vec<i8>,
    /// The descended state of each visited read, in visit order.
    pub pool: Vec<Vec<i8>>,
    /// What the schedule did.
    pub report: PwReport,
}

/// The source's `max_len` and `defect_depth` defaults for the schedule.
const PW_MAX_LEN: usize = 32;
const PW_DEFECT_DEPTH: u32 = 8;
/// The anneal temperature in milli, and the sweeps of one anneal cycle.
const PW_TEMP: f64 = 250.0;
const PW_CYCLE_SWEEPS: u32 = 1;
const PW_CROSSOVER_ROUNDS: u64 = 3;
/// Rounds of worm and natural-move descent in `alternate`.
const ALTERNATE_ROUNDS: usize = 10;

struct VisitPhase {
    pool: Vec<Vec<i8>>,
    visited: Vec<usize>,
    read_seconds: Vec<f64>,
}

struct CrossoverPhase {
    state: Vec<i8>,
    pre_crossover: i64,
    crossover_blocks: u64,
    crossover_rounds: u64,
}

struct PwContext<'a> {
    greedy: &'a Greedy,
    pw: &'a PairWorm,
    seed: u64,
    work: Work,
    cancel: Option<(&'a CancelToken, Option<u64>)>,
    started: Instant,
}

impl PwContext<'_> {
    fn used(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn cancelled(&self) -> bool {
        self.cancel
            .is_some_and(|(token, mark)| token.is_cancelled(mark))
    }

    fn strict(&self, s: &mut [i8], k: u64) -> Result<(), DescentError> {
        let opts = WormOptions {
            max_len: PW_MAX_LEN,
            defect_depth: PW_DEFECT_DEPTH,
            ..WormOptions::default()
        };
        self.pw
            .descend(self.greedy.ising(), s, &opts, self.seed.wrapping_add(k))
            .map(|_| ())
    }

    fn alternate(&self, s: &mut [i8], k: u64) -> Result<(), DescentError> {
        let ising = self.greedy.ising();
        self.greedy.descend(s, self.cancel)?;
        let mut e = ising.energy(s);
        for _ in 0..ALTERNATE_ROUNDS {
            self.strict(s, k)?;
            self.greedy.descend(s, self.cancel)?;
            let next = ising.energy(s);
            if next == e {
                break;
            }
            e = next;
        }
        Ok(())
    }

    fn visit_reads(
        &self,
        reads: &[Vec<i8>],
        reserve: f64,
        read_limit: f64,
    ) -> Result<VisitPhase, DescentError> {
        let ising = self.greedy.ising();
        let energies: Vec<i64> = reads.iter().map(|r| ising.energy(r)).collect();
        let mut order: Vec<usize> = (0..reads.len()).collect();
        order.sort_by_key(|&r| energies[r]);
        let mut pool: Vec<Vec<i8>> = Vec::new();
        let mut visited = Vec::new();
        let mut read_seconds: Vec<f64> = Vec::new();
        for (k, &r) in order.iter().enumerate() {
            if k > 0 && self.stop_visits(k, &read_seconds, reserve, read_limit) {
                break;
            }
            if self.cancelled() {
                return Err(DescentError::Cancelled);
            }
            let t0 = self.used();
            let mut s = reads[r].clone();
            self.alternate(&mut s, k as u64)?;
            pool.push(s);
            visited.push(r);
            read_seconds.push(self.used() - t0);
        }
        Ok(VisitPhase {
            pool,
            visited,
            read_seconds,
        })
    }

    fn stop_visits(&self, k: usize, read_seconds: &[f64], reserve: f64, read_limit: f64) -> bool {
        match self.work {
            Work::Fixed { reads, .. } => k >= reads,
            Work::Budget => {
                let est = read_seconds.iter().copied().fold(0.0, f64::max);
                self.used() + est + reserve > read_limit
            }
        }
    }

    fn crossover_phase(&self, pool: &[Vec<i8>]) -> Result<CrossoverPhase, DescentError> {
        let ising = self.greedy.ising();
        let pool_energies: Vec<i64> = pool.iter().map(|s| ising.energy(s)).collect();
        let best = (0..pool.len())
            .min_by_key(|&i| pool_energies[i])
            .unwrap_or_default();
        let pre_crossover = pool_energies[best];
        let mut s = pool[best].clone();
        let mut crossover_blocks = 0;
        let mut crossover_rounds = 0;
        if pool.len() > 1 {
            let others: Vec<Vec<i8>> = pool
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != best)
                .map(|(_, x)| x.clone())
                .collect();
            for round in 0..PW_CROSSOVER_ROUNDS {
                let mut next = s.clone();
                let blocks =
                    self.pw
                        .crossover(ising, &mut next, &others, &CrossoverOptions::default())?;
                if blocks == 0 {
                    break;
                }
                crossover_blocks += blocks;
                crossover_rounds = round + 1;
                self.alternate(&mut next, 1000 + round)?;
                s = next;
            }
        }
        Ok(CrossoverPhase {
            state: s,
            pre_crossover,
            crossover_blocks,
            crossover_rounds,
        })
    }

    fn anneal_phase(
        &self,
        s: &mut Vec<i8>,
        mut best_energy: i64,
        reserve: f64,
    ) -> Result<u64, DescentError> {
        let ising = self.greedy.ising();
        let anneal = WormOptions {
            max_sweeps: PW_CYCLE_SWEEPS,
            max_len: PW_MAX_LEN,
            temp: PW_TEMP,
            ..WormOptions::default()
        };
        let mut cycles = 0_u64;
        let mut cycle_cost = 0.0_f64;
        loop {
            let more = match self.work {
                Work::Fixed { anneal_cycles, .. } => cycles < anneal_cycles,
                Work::Budget => PW_BUDGET_SECONDS - self.used() > cycle_cost + reserve,
            };
            if !more {
                break;
            }
            if self.cancelled() {
                return Err(DescentError::Cancelled);
            }
            let t0 = self.used();
            let mut a = s.clone();
            self.pw.descend(
                ising,
                &mut a,
                &anneal,
                self.seed.wrapping_add(3000 + cycles),
            )?;
            self.alternate(&mut a, 4000 + cycles)?;
            let e = ising.energy(&a);
            if e < best_energy {
                best_energy = e;
                *s = a;
            }
            cycles += 1;
            cycle_cost = cycle_cost.max(self.used() - t0);
        }
        Ok(cycles)
    }
}

/// The research `pw` schedule with default options.
///
/// The reads are visited from the lowest energy up, each through natural-move
/// descent alternated with the strict pair worm. Under [`Work::Budget`] the
/// reads take the first 0.05 s plus 45 percent of the rest of the budget.
/// The best visited state then takes improving blocks from the others
/// (crossover, up to three rounds), and anneal-quench cycles of the worm
/// keep the best quenched state for the rest of the budget.
///
/// # Errors
///
/// [`DescentError::Empty`] for no reads, [`DescentError::Length`] or
/// [`DescentError::Value`] for a read that does not fit the model, and
/// [`DescentError::Cancelled`] when the token abandons the watermark.
pub fn schedule_pw(
    greedy: &Greedy,
    pw: &PairWorm,
    reads: &[Vec<i8>],
    seed: u64,
    work: Work,
    cancel: Option<(&CancelToken, Option<u64>)>,
) -> Result<PwOutcome, DescentError> {
    let ising = greedy.ising();
    if reads.is_empty() {
        return Err(DescentError::Empty);
    }
    for read in reads {
        check(ising, read)?;
    }
    let ctx = PwContext {
        greedy,
        pw,
        seed,
        work,
        cancel,
        started: Instant::now(),
    };
    let limit = PW_BUDGET_SECONDS;
    let reserve = f64::min(0.02, 0.1 * limit);
    let read_limit = f64::min(limit, 0.05 + 0.45 * limit);

    let visits = ctx.visit_reads(reads, reserve, read_limit)?;
    let mut crossed = ctx.crossover_phase(&visits.pool)?;
    let pre_anneal = ising.energy(&crossed.state);
    let anneal_cycles = ctx.anneal_phase(&mut crossed.state, pre_anneal, reserve)?;

    let report = PwReport {
        policy: PW_POLICY,
        budget_seconds: PW_BUDGET_SECONDS,
        work,
        reads_used: visits.pool.len(),
        visited: visits.visited,
        read_seconds: visits.read_seconds,
        crossover_blocks: crossed.crossover_blocks,
        crossover_rounds: crossed.crossover_rounds,
        pre_crossover: crossed.pre_crossover,
        pre_anneal,
        anneal_cycles,
        energy: ising.energy(&crossed.state),
        elapsed_seconds: ctx.used(),
    };
    Ok(PwOutcome {
        state: crossed.state,
        pool: visits.pool,
        report,
    })
}
