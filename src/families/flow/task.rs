//! Payload parsing and the link task of a square-link instance.

use std::fmt;

use quip_solver_core::families::FamilyContext;
use quip_solver_core::ising_generators::descriptor::{Contract, Params, Value};
use quip_solver_core::ising_generators::flow::FLOW_V1;
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::ising_generators::polariton::POLARITON_V1;
use quip_solver_core::ising_generators::square::{charges, Boundary, SquareLattice};

use crate::families::otsuka_sampler::section;

/// Metadata kind of the vertex labels: `L` as `u16`, then one `i8` label per
/// vertex in vertex order.
pub const KIND_CHARGES: u16 = 4;
/// Metadata kind of the window and the link positions: `c0` and `r0` as
/// `u16`, then the dense instance position of each link as `u32`.
pub const KIND_INCIDENCE: u16 = 5;
/// Metadata kind of the F-static request: the weight `U` as `u64`, then for
/// each link the target as `i8` and the cost as `u32`.
pub const KIND_FLOW: u16 = 9;
/// The label value of a free vertex in the `charges` section.
pub const FREE_LABEL: i8 = 127;
/// The parameter tag of the lattice side `L` in both families.
const TAG_SIDE: u16 = 3;

/// Which baseline a task runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `quip/flow-static` revision 1. Every vertex is labeled, and each link
    /// has a requested direction and a cost. The baseline is an exact
    /// min-cost circulation.
    FlowStatic,
    /// `quip/polariton-static` revision 1. Interior vertices are labeled, the
    /// boundary is free, and no link has a cost. The baseline constructs an
    /// orientation that meets every label, which has the lowest charge loss,
    /// 0.
    AdaptedP,
}

impl Mode {
    /// The mode of a contract, or `None` for any other family or revision.
    #[must_use]
    pub fn of(contract: &Contract) -> Option<Self> {
        let is =
            |c: &Contract| c.family_id == contract.family_id && c.revision == contract.revision;
        if is(&FLOW_V1) {
            Some(Self::FlowStatic)
        } else if is(&POLARITON_V1) {
            Some(Self::AdaptedP)
        } else {
            None
        }
    }

    /// The name of the mode in logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlowStatic => "f-static-min-cost-circulation",
            Self::AdaptedP => "adapted-p-compatible-charges",
        }
    }
}

/// Why an instance gives no link task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskError {
    /// The family or revision has no baseline here.
    Unsupported {
        /// The family id of the instance.
        family_id: &'static str,
        /// The revision of the instance.
        revision: u32,
    },
    /// The parameters do not parse against the schema, or have no side.
    Params,
    /// The canonical metadata check of the contract fails.
    Metadata,
    /// A metadata section is missing or does not parse.
    Section {
        /// The metadata kind.
        kind: u16,
        /// What is wrong with it.
        why: &'static str,
    },
    /// The lattice, the labels, the positions, or the costs disagree in size.
    Shape(&'static str),
}

impl fmt::Display for TaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported {
                family_id,
                revision,
            } => write!(f, "{family_id} revision {revision} has no flow baseline"),
            Self::Params => f.write_str("the family parameters do not parse"),
            Self::Metadata => f.write_str("the instance fails the canonical metadata check"),
            Self::Section { kind, why } => write!(f, "metadata section {kind}: {why}"),
            Self::Shape(why) => write!(f, "the link task is malformed: {why}"),
        }
    }
}

impl std::error::Error for TaskError {}

/// The requested direction and the cost of every link, in link order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkCosts {
    /// The requested spin of each link, `+1` or `-1`.
    pub targets: Vec<i8>,
    /// The cost of each link when its spin differs from the target.
    pub costs: Vec<u32>,
}

/// The window origin and the link positions of an `incidence` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Incidence {
    /// The cell column of lattice vertex `(0, 0)`.
    pub c0: u16,
    /// The cell row of lattice vertex `(0, 0)`.
    pub r0: u16,
    /// The dense instance position of each link, in link order.
    pub positions: Vec<u32>,
}

/// The labels of a `charges` payload for a lattice of side `side`: `None`
/// for [`FREE_LABEL`], the label otherwise. The family rules on which
/// vertices carry which labels are the canonical metadata check's business.
///
/// # Errors
///
/// [`TaskError::Section`] when the side differs or there is not exactly one
/// byte per vertex.
pub fn parse_charges(payload: &[u8], side: u16) -> Result<Vec<Option<i8>>, TaskError> {
    let bad = |why| TaskError::Section {
        kind: KIND_CHARGES,
        why,
    };
    let (head, raw) = payload
        .split_first_chunk::<2>()
        .ok_or_else(|| bad("truncated"))?;
    if u16::from_le_bytes(*head) != side {
        return Err(bad("the side differs from the parameters"));
    }
    let width = usize::from(side) + 1;
    if raw.len() != width * width {
        return Err(bad("not one label per vertex"));
    }
    Ok(raw
        .iter()
        .map(|&byte| {
            let label = i8::from_le_bytes([byte]);
            (label != FREE_LABEL).then_some(label)
        })
        .collect())
}

/// The window and link positions of an `incidence` payload for `links`
/// links on an instance of `nodes` nodes.
///
/// # Errors
///
/// [`TaskError::Section`] unless the payload holds exactly `links`
/// positions and they are a permutation of `0..nodes`.
pub fn parse_incidence(payload: &[u8], links: usize, nodes: usize) -> Result<Incidence, TaskError> {
    let bad = |why| TaskError::Section {
        kind: KIND_INCIDENCE,
        why,
    };
    let (window, rest) = payload
        .split_first_chunk::<4>()
        .ok_or_else(|| bad("truncated"))?;
    let (entries, tail) = rest.as_chunks::<4>();
    if entries.len() != links || !tail.is_empty() {
        return Err(bad("not one position per link"));
    }
    if nodes != links {
        return Err(bad("the links are not exactly the instance nodes"));
    }
    let mut seen = vec![false; nodes];
    let mut positions = Vec::with_capacity(links);
    for entry in entries {
        let position = u32::from_le_bytes(*entry);
        let slot = usize::try_from(position)
            .ok()
            .and_then(|at| seen.get_mut(at))
            .ok_or_else(|| bad("a position is out of range"))?;
        if std::mem::replace(slot, true) {
            return Err(bad("a position repeats"));
        }
        positions.push(position);
    }
    Ok(Incidence {
        c0: u16::from_le_bytes([window[0], window[1]]),
        r0: u16::from_le_bytes([window[2], window[3]]),
        positions,
    })
}

/// The targets and costs of a `flow` payload for `links` links. The weight
/// `U` is skipped: the canonical metadata check covers it.
///
/// # Errors
///
/// [`TaskError::Section`] unless the payload holds one entry per link and
/// every target is `+1` or `-1`.
pub fn parse_link_costs(payload: &[u8], links: usize) -> Result<LinkCosts, TaskError> {
    let bad = |why| TaskError::Section {
        kind: KIND_FLOW,
        why,
    };
    let (_weight, rest) = payload
        .split_first_chunk::<8>()
        .ok_or_else(|| bad("truncated"))?;
    let (entries, tail) = rest.as_chunks::<5>();
    if entries.len() != links || !tail.is_empty() {
        return Err(bad("not one request per link"));
    }
    let mut targets = Vec::with_capacity(links);
    let mut costs = Vec::with_capacity(links);
    for entry in entries {
        let target = i8::from_le_bytes([entry[0]]);
        if target != 1 && target != -1 {
            return Err(bad("a target is not +1 or -1"));
        }
        targets.push(target);
        costs.push(u32::from_le_bytes([entry[1], entry[2], entry[3], entry[4]]));
    }
    Ok(LinkCosts { targets, costs })
}

/// The direct check of one orientation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessCheck {
    /// The direct charge of every vertex, in vertex order.
    pub charges: Vec<i8>,
    /// The number of labeled vertices whose charge differs from the label.
    pub violations: u32,
    /// The cost of the links whose spin differs from the target. Always 0
    /// for a task without costs.
    pub objective: u64,
    /// The number of links whose spin differs from the target.
    pub reversed: u32,
}

impl WitnessCheck {
    /// Whether every labeled vertex holds its label.
    #[must_use]
    pub const fn feasible(&self) -> bool {
        self.violations == 0
    }
}

/// A charge request on an open square-link lattice: the labels, the
/// instance position of each link, and the optional link costs.
#[derive(Clone, Debug)]
pub struct LinkTask {
    lattice: SquareLattice,
    positions: Vec<u32>,
    labels: Vec<Option<i8>>,
    costs: Option<LinkCosts>,
}

impl LinkTask {
    /// A task on `lattice`. `positions` maps link `e` to instance node
    /// `positions[e]` and must be a permutation of `0..links`. `labels` has
    /// one entry per vertex. `costs`, when present, has one target and one
    /// cost per link.
    ///
    /// # Errors
    ///
    /// [`TaskError::Shape`] when a length disagrees with the lattice, the
    /// positions are not a permutation, or a target is not `+1` or `-1`.
    pub fn new(
        lattice: SquareLattice,
        positions: Vec<u32>,
        labels: Vec<Option<i8>>,
        costs: Option<LinkCosts>,
    ) -> Result<Self, TaskError> {
        let links = lattice.link_count() as usize;
        if labels.len() != lattice.vertex_count() as usize {
            return Err(TaskError::Shape("not one label per vertex"));
        }
        if positions.len() != links {
            return Err(TaskError::Shape("not one position per link"));
        }
        let mut seen = vec![false; links];
        for &p in &positions {
            match usize::try_from(p).ok().and_then(|at| seen.get_mut(at)) {
                Some(slot) if !*slot => *slot = true,
                _ => return Err(TaskError::Shape("the positions are not a permutation")),
            }
        }
        if let Some(costs) = &costs {
            if costs.targets.len() != links || costs.costs.len() != links {
                return Err(TaskError::Shape("not one target and one cost per link"));
            }
            if costs.targets.iter().any(|&t| t != 1 && t != -1) {
                return Err(TaskError::Shape("a target is not +1 or -1"));
            }
        }
        Ok(Self {
            lattice,
            positions,
            labels,
            costs,
        })
    }

    /// The task of a validated instance of `contract` with canonical
    /// parameters `params`. The canonical metadata check of the contract runs
    /// first, so bad metadata is rejected before any section is read.
    ///
    /// # Errors
    ///
    /// [`TaskError::Unsupported`] for a family without a baseline here,
    /// [`TaskError::Params`] or [`TaskError::Metadata`] for parameters or
    /// metadata the contract refuses, and [`TaskError::Section`] or
    /// [`TaskError::Shape`] for sections this parser refuses.
    pub fn from_instance(
        contract: &Contract,
        params: &[u8],
        instance: &Instance,
    ) -> Result<(Mode, Self), TaskError> {
        let (mode, lattice) = parse_lattice(contract, params, instance)?;
        let links = lattice.link_count() as usize;
        let metadata = instance.metadata();
        let payload = |kind| {
            section(metadata, kind).ok_or(TaskError::Section {
                kind,
                why: "missing",
            })
        };
        let labels = parse_charges(payload(KIND_CHARGES)?, lattice.side())?;
        let incidence =
            parse_incidence(payload(KIND_INCIDENCE)?, links, instance.node_ids().len())?;
        let costs = match mode {
            Mode::FlowStatic => Some(parse_link_costs(payload(KIND_FLOW)?, links)?),
            Mode::AdaptedP => None,
        };
        Ok((
            mode,
            Self::new(lattice, incidence.positions, labels, costs)?,
        ))
    }

    /// The task of a family job the session validated.
    ///
    /// # Errors
    ///
    /// As [`LinkTask::from_instance`].
    pub fn from_family(family: &FamilyContext) -> Result<(Mode, Self), TaskError> {
        Self::from_instance(family.contract(), family.params(), family.instance())
    }

    /// The lattice.
    #[must_use]
    pub const fn lattice(&self) -> &SquareLattice {
        &self.lattice
    }

    /// The instance position of each link, in link order.
    #[must_use]
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }

    /// The label of each vertex, `None` when free.
    #[must_use]
    pub fn labels(&self) -> &[Option<i8>] {
        &self.labels
    }

    /// The link targets and costs, when the task has an objective.
    #[must_use]
    pub const fn costs(&self) -> Option<&LinkCosts> {
        self.costs.as_ref()
    }

    /// The spin of each link, in link order, from one spin per instance
    /// node. `None` when the length differs.
    #[must_use]
    pub fn link_spins(&self, node_spins: &[i8]) -> Option<Vec<i8>> {
        if node_spins.len() != self.positions.len() {
            return None;
        }
        self.positions
            .iter()
            .map(|&p| node_spins.get(p as usize).copied())
            .collect()
    }

    /// The spin of each instance node from one spin per link. `None` when
    /// the length differs.
    #[must_use]
    pub fn node_spins(&self, link_spins: &[i8]) -> Option<Vec<i8>> {
        if link_spins.len() != self.positions.len() {
            return None;
        }
        let mut nodes = vec![0_i8; link_spins.len()];
        for (&p, &spin) in self.positions.iter().zip(link_spins) {
            *nodes.get_mut(p as usize)? = spin;
        }
        Some(nodes)
    }

    /// The direct check of `link_spins`, one spin per link in link order.
    /// `None` when the length differs or a spin is not `+1` or `-1`.
    #[must_use]
    pub fn check(&self, link_spins: &[i8]) -> Option<WitnessCheck> {
        let got = charges(&self.lattice, link_spins)?;
        let mut violations = 0_u32;
        for (&q, label) in got.iter().zip(&self.labels) {
            if label.is_some_and(|want| want != q) {
                violations = violations.checked_add(1)?;
            }
        }
        let (mut objective, mut reversed) = (0_u64, 0_u32);
        if let Some(costs) = &self.costs {
            for ((&spin, &target), &cost) in link_spins.iter().zip(&costs.targets).zip(&costs.costs)
            {
                if spin != target {
                    objective = objective.checked_add(u64::from(cost))?;
                    reversed = reversed.checked_add(1)?;
                }
            }
        }
        Some(WitnessCheck {
            charges: got,
            violations,
            objective,
            reversed,
        })
    }
}

fn parse_lattice(
    contract: &Contract,
    params: &[u8],
    instance: &Instance,
) -> Result<(Mode, SquareLattice), TaskError> {
    let mode = Mode::of(contract).ok_or(TaskError::Unsupported {
        family_id: contract.family_id,
        revision: contract.revision,
    })?;
    let parsed = Params::parse(contract.schema, params).map_err(|_| TaskError::Params)?;
    let construction = contract.construction.ok_or(TaskError::Metadata)?;
    if !(construction.check_metadata)(&parsed, instance) {
        return Err(TaskError::Metadata);
    }
    let side = match parsed.get(TAG_SIDE) {
        Some(Value::Unsigned(side)) => u16::try_from(side).map_err(|_| TaskError::Params)?,
        _ => return Err(TaskError::Params),
    };
    let lattice = SquareLattice::new(side, Boundary::Open).map_err(|_| TaskError::Params)?;
    Ok((mode, lattice))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn parsers_never_panic_on_arbitrary_bytes(
            payload in prop::collection::vec(any::<u8>(), 0..128),
            side in 0u16..8,
            links in 0usize..16,
            nodes in 0usize..16,
        ) {
            let _ = parse_charges(&payload, side);
            let _ = parse_incidence(&payload, links, nodes);
            let _ = parse_link_costs(&payload, links);
        }

        #[test]
        fn parse_charges_round_trips_valid_payloads(
            side in 1u16..=5,
            raw in prop::collection::vec(any::<i8>(), 36),
        ) {
            let count = (usize::from(side) + 1) * (usize::from(side) + 1);
            let mut payload = Vec::with_capacity(2 + count);
            payload.extend_from_slice(&side.to_le_bytes());
            for &b in &raw[..count] {
                payload.push(b.to_le_bytes()[0]);
            }
            let parsed = parse_charges(&payload, side).expect("valid charges payload");
            prop_assert_eq!(parsed.len(), count);
            for (&b, got) in raw[..count].iter().zip(&parsed) {
                let want = (b != FREE_LABEL).then_some(b);
                prop_assert_eq!(*got, want);
            }
        }

        #[test]
        fn parse_incidence_and_link_costs_round_trip(
            c0 in any::<u16>(),
            r0 in any::<u16>(),
            links in 1usize..=12,
            weight in any::<u64>(),
            bits in prop::collection::vec((any::<bool>(), any::<u32>()), 12),
        ) {
            let mut inc = Vec::with_capacity(4 + 4 * links);
            inc.extend_from_slice(&c0.to_le_bytes());
            inc.extend_from_slice(&r0.to_le_bytes());
            for pos in (0..links as u32).rev() {
                inc.extend_from_slice(&pos.to_le_bytes());
            }
            let got_inc = parse_incidence(&inc, links, links).expect("valid incidence");
            prop_assert_eq!(got_inc.c0, c0);
            prop_assert_eq!(got_inc.r0, r0);
            prop_assert_eq!(got_inc.positions.len(), links);

            let mut flow = Vec::with_capacity(8 + 5 * links);
            flow.extend_from_slice(&weight.to_le_bytes());
            for &(sign, cost) in &bits[..links] {
                let target: i8 = if sign { 1 } else { -1 };
                flow.push(target.to_le_bytes()[0]);
                flow.extend_from_slice(&cost.to_le_bytes());
            }
            let got_costs = parse_link_costs(&flow, links).expect("valid link costs");
            prop_assert_eq!(got_costs.targets.len(), links);
            prop_assert_eq!(got_costs.costs.len(), links);
            for (k, &(sign, cost)) in bits[..links].iter().enumerate() {
                prop_assert_eq!(got_costs.targets[k], if sign { 1 } else { -1 });
                prop_assert_eq!(got_costs.costs[k], cost);
            }
        }
    }
}
