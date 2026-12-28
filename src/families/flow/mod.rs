//! Exact structural baselines for the square-link families: a min-cost
//! circulation for `quip/flow-static` revision 1 (F-static) and a
//! compatible-charge construction for `quip/polariton-static` revision 1
//! (adapted P).
//!
//! Both families put one spin on each link of an open square-link lattice
//! (`docs/square-links.md` of quip-solver-core). Spin `+1` points from the
//! tail of a link to its head. The charge of a vertex is the signed
//! incidence times the spin, summed over its links: arrows in minus arrows
//! out. A labeled vertex must hold its label.
//!
//! The reduction starts from a baseline orientation: the requested direction
//! of every link for F-static, and spin `+1` for adapted P. Reversing a link
//! moves 2 units of charge from one end to the other, so reversals are a unit
//! flow on a network with one arc per link. A labeled vertex `v` with
//! baseline charge `Q0_v` and label `q_v` has the supply `(Q0_v - q_v) / 2`.
//! The free vertices of adapted P connect to one hub node that absorbs their
//! imbalance. The cost of an arc is the cost of reversing its link, so the
//! min-cost flow is the orientation with the lowest objective that meets
//! every label.
//!
//! [`ResidualNetwork`] adapts `Flow::add` and `Flow::solve` of the research
//! two-commodity routing solver: saturate every arc of negative cost, then
//! route each excess along a shortest path of reduced cost with Dijkstra. This
//! port bounds every capacity, checks every sum, and replaces the source
//! assertion with an infeasibility cut. A solved network is certified twice:
//! the flow conserves every supply within the capacities, and the final
//! potentials give every residual arc a nonnegative reduced cost, which proves
//! the cost optimal. A failed route returns the set of nodes the excess can
//! reach. Those nodes must send more flow out than their outgoing arcs carry,
//! which proves that no feasible orientation exists.

mod network;
mod orient;
mod task;

pub use network::{ArcId, Certificate, Cut, FlowError, ResidualNetwork, Solved};
pub use orient::{orient, Infeasibility, Orientation, Outcome};
pub use task::{
    parse_charges, parse_incidence, parse_link_costs, Incidence, LinkCosts, LinkTask, Mode,
    TaskError, WitnessCheck, FREE_LABEL, KIND_CHARGES, KIND_FLOW, KIND_INCIDENCE,
};
