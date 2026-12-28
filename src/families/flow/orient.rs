//! The exact orientation of a link task through a min-cost flow.

use std::fmt;

use quip_solver_core::ising_generators::square::charges;

use super::network::{ArcId, Certificate, Cut, FlowError, ResidualNetwork, Solved};
use super::task::LinkTask;

/// An orientation that meets every label with the lowest objective.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Orientation {
    /// The spin of each link, in link order.
    pub link_spins: Vec<i8>,
    /// The objective: the cost of the links against their target, 0 without
    /// costs.
    pub objective: u64,
    /// The number of shortest-path augmentations the solve took.
    pub augmentations: u64,
}

/// Why no orientation meets the labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Infeasibility {
    /// A label has the wrong parity for the degree of its vertex, or a size
    /// above the degree.
    Local {
        /// The vertex.
        vertex: u32,
        /// Its label.
        label: i8,
    },
    /// Every vertex is labeled and the labels do not sum to 0.
    Total {
        /// The sum of the labels.
        sum: i64,
    },
    /// A set of network nodes must send more flow out than its arcs carry.
    /// Node `vertex_count` is the hub of the free vertices.
    Cut(Cut),
}

impl fmt::Display for Infeasibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local { vertex, label } => {
                write!(f, "label {label} cannot hold at vertex {vertex}")
            }
            Self::Total { sum } => write!(f, "the labels sum to {sum}, not 0"),
            Self::Cut(cut) => write!(
                f,
                "a set of {} nodes needs {} reversals out but its arcs carry {}",
                cut.nodes.len(),
                cut.required,
                cut.capacity
            ),
        }
    }
}

/// The status of one baseline run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A certified optimum: the orientation meets every label, and the flow
    /// certificate proves no orientation that meets every label has a lower
    /// objective.
    Optimal(Orientation),
    /// A certified infeasibility: no orientation meets every label.
    Infeasible(Infeasibility),
}

impl Outcome {
    /// The status name in logs.
    #[must_use]
    pub const fn status(&self) -> &'static str {
        match self {
            Self::Optimal(_) => "certified-optimum",
            Self::Infeasible(_) => "infeasible",
        }
    }
}

/// Orient every link of `task` to meet every label with the lowest
/// objective. `cancelled` runs between graph operations.
///
/// # Errors
///
/// [`FlowError::Cancelled`] when `cancelled` fires, [`FlowError::Overflow`],
/// and [`FlowError::Certificate`] when the result fails the direct check.
pub fn orient(task: &LinkTask, cancelled: &mut dyn FnMut() -> bool) -> Result<Outcome, FlowError> {
    let lattice = task.lattice();
    let links = lattice.link_count();
    let baseline: Vec<i8> = task
        .costs()
        .map_or_else(|| vec![1; links as usize], |c| c.targets.clone());
    let start = charges(lattice, &baseline).ok_or(FlowError::Certificate("the baseline"))?;
    if let Some(infeasible) = screen_labels(task)? {
        return Ok(Outcome::Infeasible(infeasible));
    }
    if cancelled() {
        return Err(FlowError::Cancelled);
    }
    let free = task.labels().iter().any(Option::is_none);
    let (mut network, arcs) = link_network(task, &baseline, free)?;
    add_supplies(&mut network, task, &start, free)?;
    let certificate = match network.solve(cancelled)? {
        Solved::Optimal(certificate) => certificate,
        Solved::Infeasible(cut) => return Ok(Outcome::Infeasible(Infeasibility::Cut(cut))),
    };
    let link_spins: Vec<i8> = baseline
        .iter()
        .zip(&arcs)
        .map(|(&b, &arc)| if network.flow(arc) == 1 { -b } else { b })
        .collect();
    certified(task, link_spins, &certificate)
}

/// The local or total label condition that no orientation can meet, if one
/// fails. A label must fit the degree of its vertex in size and parity, and
/// labels on every vertex must sum to 0.
fn screen_labels(task: &LinkTask) -> Result<Option<Infeasibility>, FlowError> {
    let lattice = task.lattice();
    let mut free = false;
    let mut sum = 0_i64;
    for (vertex, label) in (0_u32..).zip(task.labels()) {
        let Some(label) = *label else {
            free = true;
            continue;
        };
        let degree = i16::from(lattice.degree(vertex).ok_or(FlowError::NodeOutOfRange)?);
        let q = i16::from(label);
        if q.abs() > degree || (q - degree) % 2 != 0 {
            return Ok(Some(Infeasibility::Local { vertex, label }));
        }
        sum += i64::from(label);
    }
    if !free && sum != 0 {
        return Ok(Some(Infeasibility::Total { sum }));
    }
    Ok(None)
}

/// The network with one reversal arc per link, in link order, and a hub
/// node when `free`. Returns the network and the arc of each link.
fn link_network(
    task: &LinkTask,
    baseline: &[i8],
    free: bool,
) -> Result<(ResidualNetwork, Vec<ArcId>), FlowError> {
    let lattice = task.lattice();
    let links = lattice.link_count();
    let nodes = lattice.vertex_count() as usize + usize::from(free);
    let mut network = ResidualNetwork::new(nodes)?;
    let mut arcs = Vec::with_capacity(links as usize);
    for e in 0..links {
        let link = lattice.link(e).ok_or(FlowError::NodeOutOfRange)?;
        // The baseline sends the unit from `from` to `to`, and a reversal
        // sends it back: one unit of flow from `to` to `from`.
        let (from, to) = if baseline[e as usize] == 1 {
            (link.tail, link.head)
        } else {
            (link.head, link.tail)
        };
        let cost = task.costs().map_or(0, |c| i64::from(c.costs[e as usize]));
        arcs.push(network.add_arc(to, from, 1, cost)?);
    }
    Ok((network, arcs))
}

/// The supply of every labeled vertex from its baseline charge `start`,
/// and the hub arcs of every free vertex. The hub takes the balance.
fn add_supplies(
    network: &mut ResidualNetwork,
    task: &LinkTask,
    start: &[i8],
    free: bool,
) -> Result<(), FlowError> {
    let lattice = task.lattice();
    let hub = lattice.vertex_count();
    let mut hub_supply = 0_i64;
    for (vertex, label) in (0_u32..).zip(task.labels()) {
        match *label {
            Some(q) => {
                let supply = (i64::from(start[vertex as usize]) - i64::from(q)) / 2;
                network.add_supply(vertex, supply)?;
                hub_supply -= supply;
            }
            None => {
                let degree = u32::from(lattice.degree(vertex).ok_or(FlowError::NodeOutOfRange)?);
                network.add_arc(hub, vertex, degree, 0)?;
                network.add_arc(vertex, hub, degree, 0)?;
            }
        }
    }
    if free {
        network.add_supply(hub, hub_supply)?;
    }
    Ok(())
}

/// The optimal outcome of `link_spins` once the direct check confirms it
/// meets every label at the cost the flow certificate proves.
fn certified(
    task: &LinkTask,
    link_spins: Vec<i8>,
    certificate: &Certificate,
) -> Result<Outcome, FlowError> {
    let check = task
        .check(&link_spins)
        .ok_or(FlowError::Certificate("the orientation does not check"))?;
    if !check.feasible() {
        return Err(FlowError::Certificate("the orientation breaks a label"));
    }
    if i64::try_from(check.objective).ok() != Some(certificate.cost) {
        return Err(FlowError::Certificate(
            "the objective differs from the flow cost",
        ));
    }
    Ok(Outcome::Optimal(Orientation {
        link_spins,
        objective: check.objective,
        augmentations: certificate.augmentations,
    }))
}
