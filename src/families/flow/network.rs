//! A residual network with an exact min-cost flow solve and its
//! certificates.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;

/// Why a flow computation stopped without a result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowError {
    /// A sum, a distance, or a potential does not fit `i64`, or an index
    /// does not fit `u32`.
    Overflow,
    /// The cancel check fired between two graph operations.
    Cancelled,
    /// An arc or a supply names a node the network does not have.
    NodeOutOfRange,
    /// The supplies do not sum to 0.
    Unbalanced,
    /// A result failed its own certificate. This is a defect of the solver.
    Certificate(&'static str),
}

impl fmt::Display for FlowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow => f.write_str("a flow quantity overflows"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::NodeOutOfRange => f.write_str("a node is out of range"),
            Self::Unbalanced => f.write_str("the supplies do not sum to 0"),
            Self::Certificate(why) => write!(f, "the flow certificate fails: {why}"),
        }
    }
}

impl std::error::Error for FlowError {}

/// An arc of a [`ResidualNetwork`], as [`ResidualNetwork::add_arc`] returns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArcId(u32);

/// The optimality certificate of a solved network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    /// The total cost of the flow.
    pub cost: i64,
    /// A node potential that gives every residual arc a nonnegative reduced
    /// cost.
    pub potentials: Vec<i64>,
    /// The number of shortest-path augmentations.
    pub augmentations: u64,
}

/// An infeasibility certificate: a set of nodes whose supply exceeds the
/// capacity of the arcs that leave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The nodes of the set, ascending.
    pub nodes: Vec<u32>,
    /// The sum of their supplies: the net flow that must leave the set.
    pub required: i64,
    /// The total capacity of the arcs from the set to the other nodes.
    pub capacity: i64,
}

/// The result of [`ResidualNetwork::solve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Solved {
    /// A feasible flow of minimum cost.
    Optimal(Certificate),
    /// No feasible flow exists.
    Infeasible(Cut),
}

/// A residual network with bounded integral capacities and integer costs.
/// Each arc is stored with its reverse: arc `2k` and arc `2k + 1`.
#[derive(Clone, Debug)]
pub struct ResidualNetwork {
    head: Vec<u32>,
    cap: Vec<u32>,
    cost: Vec<i64>,
    out: Vec<Vec<u32>>,
    supply: Vec<i64>,
}

/// The sentinel of an unreached node or an empty predecessor.
const NONE: u32 = u32::MAX;

impl ResidualNetwork {
    /// A network of `nodes` nodes with no arcs and no supply.
    ///
    /// # Errors
    ///
    /// [`FlowError::Overflow`] when `nodes` does not fit `u32`.
    pub fn new(nodes: usize) -> Result<Self, FlowError> {
        if u32::try_from(nodes).map_or(true, |n| n == NONE) {
            return Err(FlowError::Overflow);
        }
        Ok(Self {
            head: Vec::new(),
            cap: Vec::new(),
            cost: Vec::new(),
            out: vec![Vec::new(); nodes],
            supply: vec![0; nodes],
        })
    }

    /// The number of nodes.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.out.len()
    }

    /// The number of arcs, not counting reverses.
    #[must_use]
    pub fn arcs(&self) -> usize {
        self.head.len() / 2
    }

    /// Add an arc from `tail` to `head` with `capacity` and a cost per unit.
    ///
    /// # Errors
    ///
    /// [`FlowError::NodeOutOfRange`] for an unknown node and
    /// [`FlowError::Overflow`] when the arc count or the negated cost does
    /// not fit.
    pub fn add_arc(
        &mut self,
        tail: u32,
        head: u32,
        capacity: u32,
        cost: i64,
    ) -> Result<ArcId, FlowError> {
        let nodes = self.out.len();
        if tail as usize >= nodes || head as usize >= nodes {
            return Err(FlowError::NodeOutOfRange);
        }
        let k = u32::try_from(self.head.len()).map_err(|_| FlowError::Overflow)?;
        if k.checked_add(2).is_none_or(|end| end == NONE) {
            return Err(FlowError::Overflow);
        }
        let back = cost.checked_neg().ok_or(FlowError::Overflow)?;
        self.head.extend([head, tail]);
        self.cap.extend([capacity, 0]);
        self.cost.extend([cost, back]);
        self.out[tail as usize].push(k);
        self.out[head as usize].push(k + 1);
        Ok(ArcId(k / 2))
    }

    /// Add `amount` to the supply of `node`: the net flow that must leave
    /// it. A negative supply is a demand.
    ///
    /// # Errors
    ///
    /// [`FlowError::NodeOutOfRange`] or [`FlowError::Overflow`].
    pub fn add_supply(&mut self, node: u32, amount: i64) -> Result<(), FlowError> {
        let slot = self
            .supply
            .get_mut(node as usize)
            .ok_or(FlowError::NodeOutOfRange)?;
        *slot = slot.checked_add(amount).ok_or(FlowError::Overflow)?;
        Ok(())
    }

    /// The flow on `arc`.
    #[must_use]
    pub fn flow(&self, arc: ArcId) -> u32 {
        self.cap.get(arc.0 as usize * 2 + 1).copied().unwrap_or(0)
    }

    /// The tail of directed residual arc `k`.
    fn tail(&self, k: usize) -> u32 {
        self.head[k ^ 1]
    }

    /// Solve for a minimum-cost flow that meets every supply. The network
    /// must carry no flow yet. `cancelled` runs before each augmentation, and
    /// a `true` stops the solve.
    ///
    /// # Errors
    ///
    /// [`FlowError::Unbalanced`], [`FlowError::Overflow`],
    /// [`FlowError::Cancelled`], or [`FlowError::Certificate`] when a result
    /// fails its own check.
    pub fn solve(&mut self, cancelled: &mut dyn FnMut() -> bool) -> Result<Solved, FlowError> {
        self.check_balanced()?;
        let nodes = self.out.len();
        let mut excess = self.saturate_negative()?;
        let mut potentials = vec![0_i64; nodes];
        let mut dist = vec![i64::MAX; nodes];
        let mut prev = vec![NONE; nodes];
        let mut augmentations = 0_u64;
        while excess.iter().any(|&x| x > 0) {
            if cancelled() {
                return Err(FlowError::Cancelled);
            }
            let Some(target) = self.shortest_path(&excess, &potentials, &mut dist, &mut prev)?
            else {
                return self.cut(&dist).map(Solved::Infeasible);
            };
            let reach = dist[target];
            for (p, &d) in potentials.iter_mut().zip(&dist) {
                *p = p.checked_add(d.min(reach)).ok_or(FlowError::Overflow)?;
            }
            let (source, units) = self.bottleneck(&prev, &excess, target)?;
            self.augment(&prev, target, units)?;
            excess[source] -= i64::from(units);
            excess[target] += i64::from(units);
            augmentations += 1;
        }
        let cost = self.certify(&potentials)?;
        Ok(Solved::Optimal(Certificate {
            cost,
            potentials,
            augmentations,
        }))
    }

    /// Check that the supplies sum to 0.
    fn check_balanced(&self) -> Result<(), FlowError> {
        let total = self
            .supply
            .iter()
            .try_fold(0_i64, |acc, &s| acc.checked_add(s))
            .ok_or(FlowError::Overflow)?;
        if total != 0 {
            return Err(FlowError::Unbalanced);
        }
        Ok(())
    }

    /// Saturate every arc of negative cost, so that every residual arc
    /// starts with a nonnegative cost and the potentials can start at 0.
    /// Returns the excess of every node after the saturation.
    fn saturate_negative(&mut self) -> Result<Vec<i64>, FlowError> {
        let mut excess = self.supply.clone();
        for k in (0..self.head.len()).step_by(2) {
            if self.cost[k] >= 0 || self.cap[k] == 0 {
                continue;
            }
            let units = self.cap[k];
            self.cap[k] = 0;
            self.cap[k + 1] = self.cap[k + 1]
                .checked_add(units)
                .ok_or(FlowError::Overflow)?;
            let (tail, head) = (self.tail(k) as usize, self.head[k] as usize);
            excess[tail] = excess[tail]
                .checked_sub(i64::from(units))
                .ok_or(FlowError::Overflow)?;
            excess[head] = excess[head]
                .checked_add(i64::from(units))
                .ok_or(FlowError::Overflow)?;
        }
        Ok(excess)
    }

    /// Dijkstra on reduced costs from every node with excess. Returns the
    /// first deficit node it settles, or `None` when it reaches none. `dist`
    /// and `prev` hold the search tree afterwards.
    fn shortest_path(
        &self,
        excess: &[i64],
        potentials: &[i64],
        dist: &mut [i64],
        prev: &mut [u32],
    ) -> Result<Option<usize>, FlowError> {
        dist.fill(i64::MAX);
        prev.fill(NONE);
        let mut heap = BinaryHeap::new();
        for (v, &x) in excess.iter().enumerate() {
            if x > 0 {
                dist[v] = 0;
                heap.push(Reverse((0_i64, v)));
            }
        }
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            if excess[u] < 0 {
                return Ok(Some(u));
            }
            for &k in &self.out[u] {
                let k = k as usize;
                if self.cap[k] == 0 {
                    continue;
                }
                let v = self.head[k] as usize;
                let step = self.cost[k]
                    .checked_add(potentials[u])
                    .and_then(|c| c.checked_sub(potentials[v]))
                    .ok_or(FlowError::Overflow)?;
                let nd = d.checked_add(step).ok_or(FlowError::Overflow)?;
                if nd < dist[v] {
                    dist[v] = nd;
                    prev[v] = k as u32;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
        Ok(None)
    }

    /// The source of the path to `target` in `prev`, and the units it can
    /// carry: the least of its residual capacities, the source excess, and
    /// the target deficit.
    fn bottleneck(
        &self,
        prev: &[u32],
        excess: &[i64],
        target: usize,
    ) -> Result<(usize, u32), FlowError> {
        let mut units = u32::MAX;
        let mut v = target;
        while prev[v] != NONE {
            let k = prev[v] as usize;
            units = units.min(self.cap[k]);
            v = self.tail(k) as usize;
        }
        let source = v;
        let room = |x: i64| u32::try_from(x).unwrap_or(u32::MAX);
        let deficit = excess[target].checked_neg().ok_or(FlowError::Overflow)?;
        units = units.min(room(excess[source])).min(room(deficit));
        Ok((source, units))
    }

    /// Push `units` along the path to `target` in `prev`.
    fn augment(&mut self, prev: &[u32], target: usize, units: u32) -> Result<(), FlowError> {
        let mut v = target;
        while prev[v] != NONE {
            let k = prev[v] as usize;
            self.cap[k] -= units;
            self.cap[k ^ 1] = self.cap[k ^ 1]
                .checked_add(units)
                .ok_or(FlowError::Overflow)?;
            v = self.tail(k) as usize;
        }
        Ok(())
    }

    /// The cut of the nodes that `dist` reached, checked to prove
    /// infeasibility.
    fn cut(&self, dist: &[i64]) -> Result<Cut, FlowError> {
        let inside: Vec<bool> = dist.iter().map(|&d| d != i64::MAX).collect();
        let nodes: Vec<u32> = (0_u32..)
            .zip(&inside)
            .filter_map(|(v, &is)| is.then_some(v))
            .collect();
        let (required, capacity) = self.cut_balance(&inside)?;
        if required <= capacity {
            return Err(FlowError::Certificate(
                "the cut does not prove infeasibility",
            ));
        }
        Ok(Cut {
            nodes,
            required,
            capacity,
        })
    }

    /// The supply of the nodes marked in `inside`, and the total capacity of
    /// the arcs from them to the other nodes. A set whose supply exceeds the
    /// capacity proves that no feasible flow exists.
    ///
    /// # Errors
    ///
    /// [`FlowError::NodeOutOfRange`] when `inside` is not one entry per
    /// node, and [`FlowError::Overflow`].
    pub fn cut_balance(&self, inside: &[bool]) -> Result<(i64, i64), FlowError> {
        if inside.len() != self.out.len() {
            return Err(FlowError::NodeOutOfRange);
        }
        let mut required = 0_i64;
        for (&s, &is) in self.supply.iter().zip(inside) {
            if is {
                required = required.checked_add(s).ok_or(FlowError::Overflow)?;
            }
        }
        let mut capacity = 0_i64;
        for k in (0..self.head.len()).step_by(2) {
            let (tail, head) = (self.tail(k) as usize, self.head[k] as usize);
            if inside[tail] && !inside[head] {
                let full = i64::from(self.cap[k]) + i64::from(self.cap[k + 1]);
                capacity = capacity.checked_add(full).ok_or(FlowError::Overflow)?;
            }
        }
        Ok((required, capacity))
    }

    /// Check the current flow against `potentials` and return its cost: every
    /// node sends out exactly its supply, and every residual arc has a
    /// nonnegative reduced cost, which proves the flow has the least cost.
    ///
    /// # Errors
    ///
    /// [`FlowError::Certificate`] when a check fails, and
    /// [`FlowError::Overflow`].
    pub fn certify(&self, potentials: &[i64]) -> Result<i64, FlowError> {
        if potentials.len() != self.out.len() {
            return Err(FlowError::Certificate("not one potential per node"));
        }
        let mut net = vec![0_i64; self.out.len()];
        let mut cost = 0_i64;
        for k in (0..self.head.len()).step_by(2) {
            let flow = i64::from(self.cap[k + 1]);
            let (tail, head) = (self.tail(k) as usize, self.head[k] as usize);
            net[tail] = net[tail].checked_add(flow).ok_or(FlowError::Overflow)?;
            net[head] = net[head].checked_sub(flow).ok_or(FlowError::Overflow)?;
            cost = flow
                .checked_mul(self.cost[k])
                .and_then(|c| c.checked_add(cost))
                .ok_or(FlowError::Overflow)?;
        }
        if net != self.supply {
            return Err(FlowError::Certificate("a supply is not met"));
        }
        for k in 0..self.head.len() {
            if self.cap[k] == 0 {
                continue;
            }
            let reduced = i128::from(self.cost[k]) + i128::from(potentials[self.tail(k) as usize])
                - i128::from(potentials[self.head[k] as usize]);
            if reduced < 0 {
                return Err(FlowError::Certificate(
                    "a residual arc has a negative reduced cost",
                ));
            }
        }
        Ok(cost)
    }
}
