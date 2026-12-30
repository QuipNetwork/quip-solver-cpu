//! The routing gadget-repair postprocess policy `gadget-repair/1`.
//!
//! Port of the research constraints repair for the two-commodity routing
//! cell: the gadget extraction of `gadgets.py` for `two-commodity-routing`,
//! `repair_init` and `repair_run` of `repair.c` (unit moves, ejection chains
//! over the gadget neighbourhood, and tabu search, all with incremental local
//! fields), and the schedule of `one_model` in `run.py` with its default
//! options. The routing cell has no auxiliary spins, so the closed-form
//! auxiliary minimization of the source is not ported. Energies are integer
//! milli.
//!
//! A routing instance gives the chain and commodity mapping. Arc `a` owns the
//! commodity 1 spin `x1` and the two commodity 2 chain spins. A unit is one
//! spin, one chain, or a pair of units that share a gadget. The extraction
//! checks the mapping and the chain couplers before any state is touched.
//!
//! The source reads the thread CPU clock at fixed places, to stop each repair.
//! [`Work::Budget`] reads the elapsed time on the job thread against the
//! declared 0.05 s. [`Work::Fixed`] replaces the clock by counts of clock
//! reads, so the result depends only on the inputs and the seed. A repair
//! never proves feasibility: [`check_routing`] counts the conservation and
//! capacity defects of a state directly.

mod repair;
mod structure;

use std::fmt;
use std::time::Instant;

use quip_solver_core::CancelToken;

use super::greedy::{DescentError, Greedy, MoveError};

pub use repair::{ChainStarts, Repair, RepairOptions};
pub use structure::{arcs_of, check_routing, check_spin_cover, is_feasible, ArcMap, Structure};

/// The postprocess policy: natural-move descent, then the gadget repair.
/// Versioned apart from any family revision.
pub const GADGET_POLICY: &str = "gadget-repair/1";

/// The declared budget of one job, from the `two-commodity-routing` entry of
/// `targets-pp.json`.
pub const GADGET_BUDGET_SECONDS: f64 = 0.05;

/// The reads the repair starts from, besides the majority vote.
const READS_USED: usize = 4;
/// The most reads that vote.
const VOTERS: usize = 8;

/// Why a routing instance or a model cannot run the repair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GadgetError {
    /// The instance has no routing section.
    NoSection,
    /// The routing section does not follow its layout.
    Layout(&'static str),
    /// The model has no arcs.
    NoArcs,
    /// An arc names a node that the section does not list.
    ArcNode {
        /// The arc position.
        arc: usize,
        /// The node it names.
        node: u32,
    },
    /// An arc starts and ends at one node.
    SelfLoop {
        /// The arc position.
        arc: usize,
    },
    /// An arc names a spin outside the model.
    SpinOutside {
        /// The arc position.
        arc: usize,
        /// The spin it names.
        spin: u32,
    },
    /// The two chain spins of an arc are one spin.
    ChainRepeat {
        /// The arc position.
        arc: usize,
    },
    /// A spin serves two roles: two arcs, or a chain and a commodity 1 spin.
    SpinReused {
        /// The arc position of the second use.
        arc: usize,
        /// The spin.
        spin: u32,
    },
    /// The arcs do not map every spin of the model once.
    SpinCount {
        /// The spins the arcs map.
        mapped: usize,
        /// The spins in the model.
        spins: usize,
    },
    /// The two chain spins of an arc share no ferromagnetic coupler.
    ChainCoupler {
        /// The arc position.
        arc: usize,
    },
    /// The commodity 1 spin of an arc and its first chain spin share no
    /// coupler, so the capacity term has no place.
    CapacityCoupler {
        /// The arc position.
        arc: usize,
    },
    /// The instance fails the family validation.
    Invalid,
    /// The instance does not fit the job graph.
    Fit,
    /// A move list or a model is not valid for the descent.
    Moves(MoveError),
}

impl fmt::Display for GadgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSection => write!(f, "the instance has no routing section"),
            Self::Layout(why) => write!(f, "the routing section is malformed: {why}"),
            Self::NoArcs => write!(f, "the routing model has no arcs"),
            Self::ArcNode { arc, node } => {
                write!(
                    f,
                    "arc {arc} names node {node}, which the model does not list"
                )
            }
            Self::SelfLoop { arc } => write!(f, "arc {arc} starts and ends at one node"),
            Self::SpinOutside { arc, spin } => {
                write!(f, "arc {arc} names spin {spin} outside the model")
            }
            Self::ChainRepeat { arc } => {
                write!(f, "the two chain spins of arc {arc} are one spin")
            }
            Self::SpinReused { arc, spin } => {
                write!(
                    f,
                    "arc {arc} maps spin {spin}, which another role already holds"
                )
            }
            Self::SpinCount { mapped, spins } => {
                write!(f, "the arcs map {mapped} spins of a model with {spins}")
            }
            Self::ChainCoupler { arc } => {
                write!(f, "the chain of arc {arc} has no ferromagnetic coupler")
            }
            Self::CapacityCoupler { arc } => {
                write!(f, "arc {arc} has no coupler between its commodity spins")
            }
            Self::Invalid => write!(f, "the instance fails the routing validation"),
            Self::Fit => write!(f, "the routing instance does not fit the job graph"),
            Self::Moves(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for GadgetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Moves(e) => Some(e),
            _ => None,
        }
    }
}

/// How much work the schedule does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Work {
    /// Run against [`GADGET_BUDGET_SECONDS`] of elapsed time on the calling
    /// thread, as the research ran against process CPU time on one core. The
    /// clock decides the read count and where each repair stops, so the
    /// result depends on the host and its load.
    Budget,
    /// Descend `descended` reads (always at least one), and give the repair
    /// of start `k` `ticks[k]` clock reads that report time left. The result
    /// depends only on the inputs and the seed.
    Fixed {
        /// The reads that get the natural-move descent.
        descended: usize,
        /// The clock reads each start survives. A start with no entry is
        /// skipped, as the source skips a start with no time left.
        ticks: Vec<u64>,
    },
}

/// The statistics of one repair, as `repair_run` returns them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepairStats {
    /// Tabu iterations.
    pub iterations: i64,
    /// Ejection chains kept.
    pub chains_kept: i64,
    /// Chain sweeps.
    pub sweeps: i64,
    /// Tabu steps.
    pub steps: i64,
    /// New best states in the tabu search.
    pub new_bests: i64,
}

/// One repaired start, for the job log.
#[derive(Clone, Debug, PartialEq)]
pub struct StartReport {
    /// The input position of the read, or `None` for the majority vote.
    pub read: Option<usize>,
    /// The energy of the start, rescored from the model.
    pub start_energy: i64,
    /// The energy after the repair, rescored from the model.
    pub energy: i64,
    /// What the repair did.
    pub stats: RepairStats,
    /// The clock reads the repair made. A [`Work::Fixed`] run replays them.
    pub ticks: u64,
    /// The measured time of the repair, in seconds.
    pub seconds: f64,
}

/// What a schedule did, for the job log.
#[derive(Clone, Debug, PartialEq)]
pub struct GadgetReport {
    /// [`GADGET_POLICY`].
    pub policy: &'static str,
    /// The declared budget, [`GADGET_BUDGET_SECONDS`], whatever the work mode.
    pub budget_seconds: f64,
    /// The work mode of this run.
    pub work: Work,
    /// The reads that got the natural-move descent.
    pub descended: usize,
    /// The best energy after the descent.
    pub descent_best: i64,
    /// Each repaired start, in order.
    pub starts: Vec<StartReport>,
    /// The final energy, rescored from the model.
    pub energy: i64,
    /// The measured time of the whole schedule, in seconds.
    pub elapsed_seconds: f64,
}

/// The result of a schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct GadgetOutcome {
    /// The final state: the lowest energy over the descended reads and the
    /// repaired starts.
    pub state: Vec<i8>,
    /// The repaired state of each start, in order.
    pub pool: Vec<Vec<i8>>,
    /// What the schedule did.
    pub report: GadgetReport,
}

/// How a repair stops.
#[derive(Clone, Copy)]
pub enum ClockSpec<'a> {
    /// Stop after this many seconds of elapsed time.
    Seconds(f64, Option<(&'a CancelToken, Option<u64>)>),
    /// Stop at the clock read after this many reads.
    Ticks(u64, Option<(&'a CancelToken, Option<u64>)>),
}

impl fmt::Debug for ClockSpec<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Seconds(secs, cancel) => f
                .debug_tuple("Seconds")
                .field(&secs)
                .field(&cancel.map(|(_, watermark)| watermark))
                .finish(),
            Self::Ticks(ticks, cancel) => f
                .debug_tuple("Ticks")
                .field(&ticks)
                .field(&cancel.map(|(_, watermark)| watermark))
                .finish(),
        }
    }
}

/// A start state of the repair: a descended read, or the vote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Start {
    /// The input position of the read, or `None` for the majority vote.
    pub read: Option<usize>,
    /// The descended state.
    pub state: Vec<i8>,
    /// Its energy, rescored from the model.
    pub energy: i64,
}

/// The reads after the natural-move descent, and the starts chosen from them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    /// The reads that got the descent.
    pub descended: usize,
    /// The lowest-energy read after the descent (the first on a tie).
    pub best: Start,
    /// The starts in repair order: the best descended reads, with the vote
    /// second.
    pub starts: Vec<Start>,
}

fn descend_reads(
    nat: &Greedy,
    reads: &[Vec<i8>],
    work: &Work,
    started: Instant,
    cancel: Option<(&CancelToken, Option<u64>)>,
) -> Result<(Vec<Vec<i8>>, usize), DescentError> {
    let ising = nat.ising();
    let raw: Vec<i64> = reads.iter().map(|r| ising.energy(r)).collect();
    let mut order: Vec<usize> = (0..reads.len()).collect();
    order.sort_by_key(|&r| raw[r]);
    let mut s_nat: Vec<Vec<i8>> = reads.to_vec();
    let mut descended = 0;
    for &r in &order {
        let stop = match work {
            Work::Fixed {
                descended: most, ..
            } => descended >= (*most).max(1),
            Work::Budget => {
                descended >= 1 && started.elapsed().as_secs_f64() >= GADGET_BUDGET_SECONDS / 2.0
            }
        };
        if stop {
            break;
        }
        nat.descend(&mut s_nat[r], cancel)?;
        descended += 1;
    }
    Ok((s_nat, descended))
}

fn majority_vote(
    nat: &Greedy,
    s_nat: &[Vec<i8>],
    top: &[usize],
    cancel: Option<(&CancelToken, Option<u64>)>,
) -> Result<Start, DescentError> {
    let ising = nat.ising();
    let mut vote: Vec<i8> = (0..ising.num_nodes())
        .map(|i| {
            let sum: i64 = top.iter().map(|&r| i64::from(s_nat[r][i])).sum();
            match sum.signum() {
                0 => s_nat[top[0]][i],
                v => i8::try_from(v).unwrap_or(1),
            }
        })
        .collect();
    nat.descend(&mut vote, cancel)?;
    let energy = ising.energy(&vote);
    Ok(Start {
        read: None,
        state: vote,
        energy,
    })
}

/// The first part of the schedule: natural-move descent on the reads in raw
/// energy order, then the start list. `started` is the start of the
/// schedule, for the half-budget stop of [`Work::Budget`].
///
/// # Errors
///
/// [`DescentError::Empty`] for no reads, [`DescentError::Length`] or
/// [`DescentError::Value`] for a read that does not fit the model, and
/// [`DescentError::Cancelled`] when the token abandons the watermark.
pub fn prepare_starts(
    nat: &Greedy,
    reads: &[Vec<i8>],
    work: &Work,
    started: Instant,
    cancel: Option<(&CancelToken, Option<u64>)>,
) -> Result<Prepared, DescentError> {
    if reads.is_empty() {
        return Err(DescentError::Empty);
    }
    for read in reads {
        nat.check(read)?;
    }
    let (s_nat, descended) = descend_reads(nat, reads, work, started, cancel)?;
    let ising = nat.ising();
    let e_nat: Vec<i64> = s_nat.iter().map(|s| ising.energy(s)).collect();
    let mut by_energy: Vec<usize> = (0..reads.len()).collect();
    by_energy.sort_by_key(|&r| e_nat[r]);
    let first_best = by_energy[0];
    let best = Start {
        read: Some(first_best),
        state: s_nat[first_best].clone(),
        energy: e_nat[first_best],
    };
    let mut starts: Vec<Start> = by_energy
        .iter()
        .take(READS_USED)
        .map(|&r| Start {
            read: Some(r),
            state: s_nat[r].clone(),
            energy: e_nat[r],
        })
        .collect();
    if descended >= 2 {
        // The vote of the best reads, ties to the best read, then
        // natural-move descent.
        let top = &by_energy[..VOTERS.min(descended)];
        starts.insert(1, majority_vote(nat, &s_nat, top, cancel)?);
    }
    Ok(Prepared {
        descended,
        best,
        starts,
    })
}

/// The research `one_model` schedule of the constraints repair with default
/// options and the majority-vote start.
///
/// The reads get the natural-move descent in raw energy order, until half the
/// budget is used or every read is done. The best four descended reads and
/// the vote of the best eight, put second, each get the repair. The best
/// start gets half of the remaining time and the others share the rest.
///
/// # Errors
///
/// [`DescentError::Empty`] for no reads, [`DescentError::Length`] or
/// [`DescentError::Value`] for a read that does not fit the model, and
/// [`DescentError::Cancelled`] when the token abandons the watermark.
pub fn schedule_gadget(
    nat: &Greedy,
    repair: &Repair,
    reads: &[Vec<i8>],
    seed: u64,
    work: &Work,
    cancel: Option<(&CancelToken, Option<u64>)>,
) -> Result<GadgetOutcome, DescentError> {
    let ising = repair.ising();
    let started = Instant::now();
    let used = || started.elapsed().as_secs_f64();
    let prepared = prepare_starts(nat, reads, work, started, cancel)?;
    let descent_best = prepared.best.energy;
    let (mut best_e, mut best_s) = (prepared.best.energy, prepared.best.state);

    let mut report_starts = Vec::new();
    let mut pool = Vec::new();
    let count = prepared.starts.len();
    for (k, start) in prepared.starts.into_iter().enumerate() {
        let spec = match work {
            Work::Fixed { ticks, .. } => match ticks.get(k) {
                Some(&limit) => ClockSpec::Ticks(limit, cancel),
                None => break,
            },
            Work::Budget => {
                let remaining = GADGET_BUDGET_SECONDS - used();
                if remaining <= 0.0 {
                    break;
                }
                let slice = if k == 0 && count > 1 {
                    remaining / 2.0
                } else {
                    remaining / (count - k) as f64
                };
                ClockSpec::Seconds(slice, cancel)
            }
        };
        let t0 = used();
        let mut s = start.state;
        let (d, stats, ticks) = repair.run(
            &mut s,
            &RepairOptions::default(),
            seed.wrapping_add(1000 * k as u64),
            spec,
        )?;
        let e = start.energy + d;
        report_starts.push(StartReport {
            read: start.read,
            start_energy: start.energy,
            energy: e,
            stats,
            ticks,
            seconds: used() - t0,
        });
        if e < best_e {
            best_e = e;
            best_s.clone_from(&s);
        }
        pool.push(s);
    }
    let report = GadgetReport {
        policy: GADGET_POLICY,
        budget_seconds: GADGET_BUDGET_SECONDS,
        work: work.clone(),
        descended: prepared.descended,
        descent_best,
        starts: report_starts,
        energy: ising.energy(&best_s),
        elapsed_seconds: used(),
    };
    Ok(GadgetOutcome {
        state: best_s,
        pool,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gadget_error_source_exposes_move_error() {
        use std::error::Error as _;
        let err = GadgetError::Moves(MoveError::Node { node: 0 });
        assert!(err.source().is_some());
        assert!(GadgetError::NoSection.source().is_none());
    }

    #[test]
    fn clock_spec_formats_with_debug() {
        let cancel = CancelToken::default();
        let secs = format!("{:?}", ClockSpec::Seconds(1.5, Some((&cancel, Some(7)))));
        let ticks = format!("{:?}", ClockSpec::Ticks(42, None));
        assert!(secs.contains("Seconds"));
        assert!(secs.contains("1.5"));
        assert!(ticks.contains("Ticks"));
        assert!(ticks.contains("42"));
    }
}
