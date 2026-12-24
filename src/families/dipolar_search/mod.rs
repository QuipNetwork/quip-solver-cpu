//! Bounded string and loop search for `quip/defects-static` revision 1.
//!
//! The family puts one dipolar island on each link of an open square
//! lattice. A state is feasible when every labeled vertex has its requested
//! charge and every pinned link has spin `+1`. The instance energy of a
//! feasible state is its physical energy: the kept dipolar couplings and the
//! field. The family has no research solver, so this module is a new search.
//!
//! A move flips a set of links that keeps every requested constraint:
//!
//! - a **loop** is a directed cycle in the current orientation, so every
//!   vertex on it keeps its charge;
//! - a **string** is a directed path between two free boundary vertices, so
//!   only free vertices change charge.
//!
//! A move is a list of canonical link ids of the open lattice. No move flips a
//! pinned link. A move may pass through an obstacle: an obstacle is a vertex
//! with the label 0, and a loop or a string keeps the charge of every vertex it
//! passes through. Obstacles constrain only the route evidence of the family.
//! [`Problem::check_move`] checks every move directly before the search scores
//! it.
//!
//! The search keeps the local field of every node and updates the full score
//! of the instance with checked integer arithmetic. At the end of each read it
//! recomputes the score from the coefficients and compares the two. Every
//! coefficient is an integer in milli, so acceptance compares exact integers.
//! The dipolar table rounds each kept coupling by at most half a milli, so two
//! states can trade places by at most one milli for each kept coupling. An
//! improvement within that bound is reported as not resolved.
//!
//! The table has the oracle calibration. It supports analytic fixtures and
//! code tests only. A request for a physical claim fails with
//! [`DipolarError::Uncalibrated`] until a calibrated record exists.

mod coefficients;
mod request;
mod search;

use std::fmt;

use quip_solver_core::ising_generators::defects::{DEFECTS, DEFECTS_SCHEMA};
use quip_solver_core::ising_generators::descriptor::Params;
use quip_solver_core::ising_generators::dipolar::{
    physical_status, Calibration, Entry, PhysicalStatus, Table,
};
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::ising_generators::square::{
    check_request, Axis, Boundary, Request as SquareRequest, SquareLattice,
};

use coefficients::{penalty_weight, schedule, Coefficients};
use request::{ascending, on_border, oracle_table, share_vertex};

pub use request::Request;
pub use search::{read_seed, State};

/// The search policy, versioned apart from the family revision.
pub const DIPOLAR_POLICY: &str = "dipolar-strings/1";

/// The largest lattice side that the tests cover. Revision 1 admits sides 2
/// and 3 only.
pub const MAX_TESTED_SIDE: u16 = 3;

/// What the result may claim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Evidence {
    /// Code tests and analytic fixtures. The table may be an oracle.
    #[default]
    Analytic,
    /// A measured physical claim. It needs a calibrated table.
    Physical,
}

/// Why a request, a state, or a run is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DipolarError {
    /// The parameter bytes do not parse or are out of bounds.
    Params,
    /// The instance metadata is not valid.
    Metadata(&'static str),
    /// The side is outside the tested sides.
    UntestedSide(u16),
    /// The request is malformed or has no feasible state.
    Request(String),
    /// A physical claim was requested, and the table has no calibration.
    Uncalibrated,
    /// The table commitment of the instance is not the rebuilt oracle table.
    CalibrationMismatch,
    /// The instance coefficients differ from the coefficients of the request.
    Coefficients,
    /// A state is not one `+1` or `-1` spin per node.
    Spins,
    /// A checked operation overflowed.
    Overflow,
    /// A move fails the direct check.
    Move(MoveFault),
    /// A state violates a requested constraint.
    Infeasible(Violations),
    /// The incremental score differs from the full recomputation.
    ScoreMismatch {
        /// The incremental score.
        incremental: i64,
        /// The recomputed score.
        full: i64,
    },
    /// The cancel token fired.
    Cancelled,
}

impl fmt::Display for DipolarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Params => f.write_str("the defects-static parameters do not parse"),
            Self::Metadata(why) => write!(f, "the defects-static metadata is invalid: {why}"),
            Self::UntestedSide(side) => write!(
                f,
                "side {side} is outside the tested sides 2 to {MAX_TESTED_SIDE}"
            ),
            Self::Request(why) => write!(f, "the defects-static request is refused: {why}"),
            Self::Uncalibrated => f.write_str(
                "insufficient physical evidence: the dipolar table has the oracle calibration, \
                 and a physical job needs a calibrated record",
            ),
            Self::CalibrationMismatch => {
                f.write_str("the table commitment is not the oracle table of the geometry")
            }
            Self::Coefficients => {
                f.write_str("the instance coefficients differ from the coefficients of the request")
            }
            Self::Spins => f.write_str("a state is not one +1 or -1 spin per node"),
            Self::Overflow => f.write_str("an energy overflows"),
            Self::Move(fault) => write!(f, "a move fails the direct check: {fault:?}"),
            Self::Infeasible(v) => write!(
                f,
                "a state violates {} labels and {} pins",
                v.labels, v.pins
            ),
            Self::ScoreMismatch { incremental, full } => write!(
                f,
                "the incremental score {incremental} differs from the full score {full}"
            ),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for DipolarError {}

/// Why a move fails the direct check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveFault {
    /// The move has no link.
    Empty,
    /// The move has more links than the lattice.
    TooLong,
    /// A link id is not a link of the lattice.
    UnknownLink(u32),
    /// A link appears twice.
    RepeatedLink(u32),
    /// A link is pinned.
    Pinned(u32),
    /// Two consecutive links share no vertex.
    NotAdjacent(u32),
    /// A link points against the walk in the current orientation.
    NotDirected(u32),
    /// The walk visits a vertex twice before it closes.
    RepeatedVertex(u32),
    /// The walk ends on a labeled vertex, so it changes that charge.
    ChargeChanged(u32),
}

/// The kind of a valid move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    /// A directed cycle.
    Loop,
    /// A directed path between two free vertices.
    String,
}

/// The violated constraints of a state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Violations {
    /// Labeled vertices whose charge differs from the label.
    pub labels: u32,
    /// Pinned links whose spin is not `+1`.
    pub pins: u32,
}

impl Violations {
    /// Whether the state meets every constraint.
    #[must_use]
    pub const fn feasible(self) -> bool {
        self.labels == 0 && self.pins == 0
    }
}

/// A validated request with its coefficients, ready to search.
#[derive(Debug)]
pub struct Problem {
    pub(super) lattice: SquareLattice,
    pub(super) request: Request,
    /// Per link.
    pub(super) pinned: Vec<bool>,
    /// The vertices a walk may start from: every vertex.
    pub(super) starts: Vec<u32>,
    pub(super) h: Vec<i64>,
    pub(super) edges: Vec<(u32, u32)>,
    pub(super) j: Vec<i64>,
    pub(super) offset: i64,
    /// `(neighbour, J)` of each node.
    pub(super) neighbours: Vec<Vec<(usize, i64)>>,
    kept: Vec<Entry>,
    weight: u64,
    dropped: u64,
    commitment: [u8; 32],
    truncation_bound: u128,
    status: PhysicalStatus,
    /// The inverse temperatures of the schedule, in 1 / milli.
    pub(super) beta: (f64, f64),
}

fn refuse_request(why: &str) -> DipolarError {
    DipolarError::Request(why.to_owned())
}

fn validate_labels(request: &Request, vertices: u32) -> Result<(), DipolarError> {
    if request.labels.len() != vertices as usize {
        return Err(refuse_request("the labels are not one per vertex"));
    }
    for (v, label) in (0u32..).zip(&request.labels) {
        match (on_border(request.side, v), label) {
            (true, None) | (false, Some(-2 | 0 | 2)) => {}
            (true, Some(_)) => return Err(refuse_request("a boundary vertex has a label")),
            (false, _) => {
                return Err(refuse_request("an interior label is not -2, 0, or +2"));
            }
        }
    }
    Ok(())
}

fn validate_positions(request: &Request, n: usize) -> Result<(), DipolarError> {
    let mut link_of = vec![None; n];
    if request.positions.len() != n {
        return Err(refuse_request("the positions are not one per link"));
    }
    for (e, &p) in (0u32..).zip(&request.positions) {
        match link_of.get_mut(p as usize) {
            Some(slot @ None) => *slot = Some(e),
            _ => {
                return Err(refuse_request(
                    "the positions are not a permutation of the nodes",
                ));
            }
        }
    }
    Ok(())
}

fn validate_obstacles(request: &Request, vertices: u32) -> Result<(), DipolarError> {
    if !ascending(&request.obstacles) {
        return Err(refuse_request("the obstacles are not strictly ascending"));
    }
    for &v in &request.obstacles {
        let zero = request.labels.get(v as usize) == Some(&Some(0));
        if v >= vertices || on_border(request.side, v) || !zero {
            return Err(refuse_request(
                "an obstacle is not an interior vertex with the label 0",
            ));
        }
    }
    Ok(())
}

fn validate_pins(
    request: &Request,
    lattice: &SquareLattice,
    n: usize,
) -> Result<Vec<bool>, DipolarError> {
    if !ascending(&request.pins) {
        return Err(refuse_request("the pins are not strictly ascending"));
    }
    let mut pinned = vec![false; n];
    for &e in &request.pins {
        let boundary = lattice.link(e).is_some_and(|link| {
            on_border(request.side, link.tail) && on_border(request.side, link.head)
        });
        if !boundary {
            return Err(refuse_request("a pin is not a boundary link"));
        }
        pinned[e as usize] = true;
    }
    Ok(pinned)
}

fn partition_table(
    lattice: &SquareLattice,
    table: &Table,
) -> Result<(Vec<Entry>, u64, u64), DipolarError> {
    let mut kept = Vec::new();
    let (mut dropped, mut kept_magnitude) = (0u64, 0u64);
    for entry in table.entries() {
        let magnitude = u64::from(entry.q.unsigned_abs());
        if share_vertex(lattice, entry.i, entry.j).ok_or(DipolarError::Overflow)? {
            kept.push(*entry);
            kept_magnitude = kept_magnitude
                .checked_add(magnitude)
                .ok_or(DipolarError::Overflow)?;
        } else {
            dropped = dropped
                .checked_add(magnitude)
                .ok_or(DipolarError::Overflow)?;
        }
    }
    Ok((kept, dropped, kept_magnitude))
}

fn build_neighbours(n: usize, edges: &[(u32, u32)], j: &[i64]) -> Vec<Vec<(usize, i64)>> {
    let mut neighbours = vec![Vec::new(); n];
    for (&(a, b), &val) in edges.iter().zip(j) {
        neighbours[a as usize].push((b as usize, val));
        neighbours[b as usize].push((a as usize, val));
    }
    neighbours
}

impl Problem {
    /// Validate `request` and build its coefficients from the oracle table,
    /// as step 6 of the contract does.
    ///
    /// # Errors
    ///
    /// [`DipolarError::UntestedSide`] for a side above [`MAX_TESTED_SIDE`],
    /// [`DipolarError::Request`] for a malformed or infeasible request, and
    /// [`DipolarError::Uncalibrated`] when `evidence` asks for a physical
    /// claim, because the table has the oracle calibration.
    pub fn new(request: Request, evidence: Evidence) -> Result<Self, DipolarError> {
        if !(2..=MAX_TESTED_SIDE).contains(&request.side) {
            return Err(DipolarError::UntestedSide(request.side));
        }
        let lattice = SquareLattice::new(request.side, Boundary::Open)
            .map_err(|e| DipolarError::Request(e.to_string()))?;
        let (vertices, links) = (lattice.vertex_count(), lattice.link_count());
        let n = links as usize;
        validate_labels(&request, vertices)?;
        validate_positions(&request, n)?;
        validate_obstacles(&request, vertices)?;
        let pinned = validate_pins(&request, &lattice, n)?;
        let square = SquareRequest {
            charges: request.labels.clone(),
            fixed: request.pins.iter().map(|&e| (e, 1)).collect(),
            fields: Vec::new(),
        };
        check_request(&lattice, &square).map_err(|e| DipolarError::Request(e.to_string()))?;

        let table = oracle_table(&lattice).ok_or(DipolarError::Overflow)?;
        if evidence == Evidence::Physical && matches!(table.calibration(), Calibration::Oracle) {
            return Err(DipolarError::Uncalibrated);
        }
        let (kept, dropped, kept_magnitude) = partition_table(&lattice, &table)?;
        let weight =
            penalty_weight(&request, links, kept_magnitude).ok_or(DipolarError::Overflow)?;
        let built =
            Coefficients::build(&lattice, &request, &kept, weight).ok_or(DipolarError::Overflow)?;
        let neighbours = build_neighbours(n, &built.edges, &built.j);
        let beta = schedule(&kept, &request);
        let starts = (0..vertices).collect();
        Ok(Self {
            starts,
            status: physical_status(&table),
            truncation_bound: table.truncation_bound(),
            commitment: table.commitment(),
            lattice,
            request,
            pinned,
            h: built.h,
            edges: built.edges,
            j: built.j,
            offset: built.offset,
            neighbours,
            kept,
            weight,
            dropped,
            beta,
        })
    }

    /// The problem of a `quip/defects-static` revision 1 instance.
    ///
    /// The contract metadata check runs first. Then the request is read from
    /// kinds 4, 5, and 8, and validated by [`Problem::new`]. The stored
    /// weight, dropped magnitude, and table commitment must equal the rebuilt
    /// values, and the instance coefficients must equal the coefficients of
    /// the request.
    ///
    /// # Errors
    ///
    /// The first failed check.
    pub fn for_instance(
        params: &[u8],
        instance: &Instance,
        evidence: Evidence,
    ) -> Result<Self, DipolarError> {
        let parsed = Params::parse(DEFECTS_SCHEMA, params).map_err(|_| DipolarError::Params)?;
        parsed.check_bounds().map_err(|_| DipolarError::Params)?;
        if !(DEFECTS.check_metadata)(&parsed, instance) {
            return Err(DipolarError::Metadata("the contract metadata check fails"));
        }
        let (request, stored) = Request::from_instance(&parsed, instance)?;
        let problem = Self::new(request, evidence)?;
        if stored.commitment != problem.commitment {
            return Err(DipolarError::CalibrationMismatch);
        }
        if stored.weight != problem.weight || stored.dropped != problem.dropped {
            return Err(DipolarError::Metadata(
                "the weight or the dropped magnitude differs",
            ));
        }
        let same = instance
            .h()
            .iter()
            .map(|&v| i64::from(v))
            .eq(problem.h.iter().copied())
            && instance.edges() == problem.edges.as_slice()
            && instance
                .j()
                .iter()
                .map(|&v| i64::from(v))
                .eq(problem.j.iter().copied())
            && instance.offset_milli() == problem.offset;
        if !same {
            return Err(DipolarError::Coefficients);
        }
        Ok(problem)
    }

    /// The validated request.
    #[must_use]
    pub const fn request(&self) -> &Request {
        &self.request
    }

    /// The open lattice.
    #[must_use]
    pub const fn lattice(&self) -> &SquareLattice {
        &self.lattice
    }

    /// The number of nodes, one per link.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.h.len()
    }

    /// The fields in milli, in node order.
    #[must_use]
    pub fn h(&self) -> &[i64] {
        &self.h
    }

    /// The edges as dense node positions, ascending.
    #[must_use]
    pub fn edges(&self) -> &[(u32, u32)] {
        &self.edges
    }

    /// The couplings in milli, one per edge.
    #[must_use]
    pub fn j(&self) -> &[i64] {
        &self.j
    }

    /// The offset in milli.
    #[must_use]
    pub const fn offset(&self) -> i64 {
        self.offset
    }

    /// The penalty weight `U` in milli.
    #[must_use]
    pub const fn weight(&self) -> u64 {
        self.weight
    }

    /// The sum of `|q|` over the table entries that the layout drops.
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// The table commitment, which names the calibration.
    #[must_use]
    pub const fn commitment(&self) -> [u8; 32] {
        self.commitment
    }

    /// The table bound on the pairs beyond `R2`, in units of `q`.
    #[must_use]
    pub const fn truncation_bound(&self) -> u128 {
        self.truncation_bound
    }

    /// What the table may claim about physics.
    #[must_use]
    pub const fn physical_status(&self) -> PhysicalStatus {
        self.status
    }

    /// The bound in milli on the rounding error of an energy difference
    /// between two states: each kept coupling is rounded by at most half a
    /// milli and its term changes by at most twice its value.
    #[must_use]
    pub fn rounding_bound_milli(&self) -> u64 {
        self.kept.len() as u64
    }

    /// The link spins of a node state.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a state of the wrong length or a value
    /// that is not `+1` or `-1`.
    pub fn link_spins(&self, spins: &[i8]) -> Result<Vec<i8>, DipolarError> {
        if spins.len() != self.nodes() || spins.iter().any(|&s| s != 1 && s != -1) {
            return Err(DipolarError::Spins);
        }
        Ok(self
            .request
            .positions
            .iter()
            .map(|&p| spins[p as usize])
            .collect())
    }

    /// The charge of every vertex for link spins `links`.
    pub(super) fn charges(&self, links: &[i8]) -> Vec<i32> {
        (0..self.lattice.vertex_count())
            .map(|v| {
                self.lattice
                    .incident(v)
                    .iter()
                    .map(|&(e, sign)| i32::from(sign) * i32::from(links[e as usize]))
                    .sum()
            })
            .collect()
    }

    /// The violated labels and pins of a node state.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a malformed state.
    pub fn violations(&self, spins: &[i8]) -> Result<Violations, DipolarError> {
        let links = self.link_spins(spins)?;
        Ok(self.link_violations(&links))
    }

    pub(super) fn link_violations(&self, links: &[i8]) -> Violations {
        let charges = self.charges(links);
        let labels = charges
            .iter()
            .zip(&self.request.labels)
            .filter(|(&q, label)| label.is_some_and(|want| i32::from(want) != q))
            .count();
        let pins = self
            .request
            .pins
            .iter()
            .filter(|&&e| links[e as usize] != 1)
            .count();
        Violations {
            labels: u32::try_from(labels).unwrap_or(u32::MAX),
            pins: u32::try_from(pins).unwrap_or(u32::MAX),
        }
    }

    /// The instance energy of a node state, without the offset, recomputed
    /// from every coefficient with checked arithmetic.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] or [`DipolarError::Overflow`].
    pub fn energy(&self, spins: &[i8]) -> Result<i64, DipolarError> {
        self.link_spins(spins)?;
        let mut total = 0i64;
        for (&h, &s) in self.h.iter().zip(spins) {
            total = total
                .checked_add(h * i64::from(s))
                .ok_or(DipolarError::Overflow)?;
        }
        for (&(a, b), &j) in self.edges.iter().zip(&self.j) {
            let pair = i64::from(spins[a as usize]) * i64::from(spins[b as usize]);
            total = total
                .checked_add(j.checked_mul(pair).ok_or(DipolarError::Overflow)?)
                .ok_or(DipolarError::Overflow)?;
        }
        Ok(total)
    }

    /// The physical energy of a node state in milli: the kept couplings and
    /// the field, without any penalty, from the table directly.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] or [`DipolarError::Overflow`].
    pub fn physical_energy(&self, spins: &[i8]) -> Result<i64, DipolarError> {
        let links = self.link_spins(spins)?;
        let mut total = 0i64;
        for entry in &self.kept {
            let pair = i64::from(links[entry.i as usize]) * i64::from(links[entry.j as usize]);
            total = total
                .checked_add(i64::from(entry.q) * pair)
                .ok_or(DipolarError::Overflow)?;
        }
        for (e, &s) in (0u32..).zip(&links) {
            let field = self.field_of(e);
            total = total
                .checked_sub(i64::from(field) * i64::from(s))
                .ok_or(DipolarError::Overflow)?;
        }
        Ok(total)
    }

    fn field_of(&self, e: u32) -> i32 {
        match self.lattice.link(e).map(|link| link.axis) {
            Some(Axis::X) => self.request.field_x,
            _ => self.request.field_y,
        }
    }

    /// The tail and head of link `e` in the orientation of spin `s`.
    pub(super) fn oriented(&self, e: u32, s: i8) -> Option<(u32, u32)> {
        let link = self.lattice.link(e)?;
        Some(if s == 1 {
            (link.tail, link.head)
        } else {
            (link.head, link.tail)
        })
    }

    pub(super) fn free(&self, v: u32) -> bool {
        self.request.labels.get(v as usize) == Some(&None)
    }
}

/// How much work one read does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Work {
    /// Exactly this many proposals per read. The result depends only on the
    /// inputs and the seed.
    Fixed {
        /// The proposals of one read.
        proposals: u64,
    },
    /// Proposals until the declared budget of elapsed time on the calling
    /// thread is spent. The clock decides the proposal count, so the result
    /// depends on the host.
    Budget {
        /// The declared seconds of one read.
        seconds: f64,
    },
}

/// What one read did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveCounts {
    /// Proposals drawn.
    pub proposed: u64,
    /// Walks that found no move.
    pub no_move: u64,
    /// Valid loop moves.
    pub loops: u64,
    /// Valid string moves.
    pub strings: u64,
    /// Moves that failed the direct check.
    pub refused: u64,
    /// Moves accepted.
    pub accepted: u64,
}

/// The final state of one read.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadOutcome {
    /// The node spins.
    pub spins: Vec<i8>,
    /// The instance energy without the offset, in milli.
    pub energy: i64,
    /// The physical energy in milli. For a feasible state it is the instance
    /// energy with the offset.
    pub physical_energy: i64,
    /// The start energy less the final energy, in milli.
    pub improvement: i64,
    /// Whether the improvement exceeds [`Problem::rounding_bound_milli`].
    pub resolved: bool,
    /// Whether the state meets every constraint.
    pub feasible: bool,
    /// Whether a supplied state was repaired before the search.
    pub repaired: bool,
    /// The work of the read.
    pub counts: MoveCounts,
    /// The measured time of the read, in seconds.
    pub seconds: f64,
}

/// What a job did.
#[derive(Clone, Debug, PartialEq)]
pub struct RunOutcome {
    /// [`DIPOLAR_POLICY`].
    pub policy: &'static str,
    /// The work mode of every read.
    pub work: Work,
    /// Whether the reads started from supplied states.
    pub warm: bool,
    /// The final state of every read, in order.
    pub reads: Vec<ReadOutcome>,
    /// The measured time of the whole job, in seconds.
    pub elapsed_seconds: f64,
}
