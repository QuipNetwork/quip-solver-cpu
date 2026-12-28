//! Routing gadget extraction and direct constraint checks.

use std::collections::{BTreeMap, BTreeSet};

use quip_solver_core::ising_generators::descriptor::Params;
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::ising_generators::routing::{
    routing_defects, RoutingDefects, ROUTING_SCHEMA,
};

use super::GadgetError;
use crate::families::otsuka_sampler::section;

/// The metadata section of the routing instance.
const ROUTING_SECTION: u16 = 7;
/// Chains kept apart from the pair units, in the source's gadget size cap.
const PAIR_CAP: usize = 40_000;

/// One arc of the routing model: its end nodes, its commodity 1 spin, and its
/// commodity 2 chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArcMap {
    /// The tail node.
    pub tail: u32,
    /// The head node.
    pub head: u32,
    /// The commodity 1 spin.
    pub x1: u32,
    /// The two commodity 2 chain spins.
    pub chain: [u32; 2],
}

fn read_word(payload: &[u8], at: usize) -> Result<u32, GadgetError> {
    payload
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or(GadgetError::Layout("the section ends early"))
}

fn to_len(v: u32) -> Result<usize, GadgetError> {
    usize::try_from(v).map_err(|_| GadgetError::Layout("a count exceeds the address space"))
}

fn parse_arc(payload: &[u8], at: usize, arc: usize, nodes: usize) -> Result<ArcMap, GadgetError> {
    let tail = read_word(payload, at)?;
    let head = read_word(payload, at + 4)?;
    let x1 = read_word(payload, at + 8)?;
    let c0 = read_word(payload, at + 12)?;
    let c1 = read_word(payload, at + 16)?;
    for node in [tail, head] {
        if to_len(node)? >= nodes {
            return Err(GadgetError::ArcNode { arc, node });
        }
    }
    Ok(ArcMap {
        tail,
        head,
        x1,
        chain: [c0, c1],
    })
}

/// The arcs of a routing instance, from its metadata section.
///
/// The layout is a `u32` node count, six bytes per node, a `u32` arc count,
/// 24 bytes per arc (five `u32` and two `u16`), and a `u16` chain strength.
/// This checks the layout and the node bounds only. [`check_routing`]
/// validates the instance in full.
///
/// # Errors
///
/// [`GadgetError::NoSection`] or [`GadgetError::Layout`] for a missing or
/// short section, and [`GadgetError::ArcNode`] for an arc that names an
/// unlisted node.
pub fn arcs_of(instance: &Instance) -> Result<Vec<ArcMap>, GadgetError> {
    let payload = section(instance.metadata(), ROUTING_SECTION).ok_or(GadgetError::NoSection)?;
    let nodes = to_len(read_word(payload, 0)?)?;
    let arcs_at = nodes
        .checked_mul(6)
        .and_then(|n| n.checked_add(4))
        .ok_or(GadgetError::Layout("the node count is too large"))?;
    let count = to_len(read_word(payload, arcs_at)?)?;
    let first = arcs_at + 4;
    let end = count
        .checked_mul(24)
        .and_then(|n| n.checked_add(first))
        .and_then(|n| n.checked_add(2))
        .ok_or(GadgetError::Layout("the arc count is too large"))?;
    if payload.len() != end {
        return Err(GadgetError::Layout("the length does not match the counts"));
    }
    let mut arcs = Vec::with_capacity(count);
    for arc in 0..count {
        arcs.push(parse_arc(payload, first + 24 * arc, arc, nodes)?);
    }
    Ok(arcs)
}

/// The gadget structure of a routing model: the units the repair flips, in
/// the source order, and the gadget neighbourhood of every unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Structure {
    /// The units: singles and chains first (the chain starts), then the
    /// pairs. Each unit is a sorted spin list.
    pub units: Vec<Vec<u32>>,
    /// The gadgets: spin sets whose energy a move can violate.
    pub gadgets: Vec<Vec<u32>>,
    /// The units before the first pair unit.
    pub n_starts: usize,
    /// CSR offsets of the gadget neighbours of each unit.
    pub gm_ptr: Vec<usize>,
    /// CSR members: the units that share a gadget with a unit.
    pub gm_idx: Vec<u32>,
}

fn validate_arcs(n: usize, arcs: &[ArcMap]) -> Result<usize, GadgetError> {
    if arcs.is_empty() {
        return Err(GadgetError::NoArcs);
    }
    let nodes = arcs
        .iter()
        .flat_map(|a| [a.tail, a.head])
        .max()
        .map_or(0, |m| m as usize + 1);
    let mut role = vec![false; n];
    for (arc, a) in arcs.iter().enumerate() {
        if a.tail == a.head {
            return Err(GadgetError::SelfLoop { arc });
        }
        if a.chain[0] == a.chain[1] {
            return Err(GadgetError::ChainRepeat { arc });
        }
        for spin in [a.x1, a.chain[0], a.chain[1]] {
            let slot = role
                .get_mut(spin as usize)
                .ok_or(GadgetError::SpinOutside { arc, spin })?;
            if *slot {
                return Err(GadgetError::SpinReused { arc, spin });
            }
            *slot = true;
        }
    }
    Ok(nodes)
}

fn collect_gadgets(nodes: usize, arcs: &[ArcMap]) -> Vec<Vec<u32>> {
    let mut per_node: Vec<[Vec<u32>; 2]> = vec![[Vec::new(), Vec::new()]; nodes];
    for a in arcs {
        for end in [a.tail, a.head] {
            let slot = &mut per_node[end as usize];
            slot[0].push(a.x1);
            slot[1].extend(a.chain);
        }
    }
    let mut gadgets: Vec<Vec<u32>> = Vec::new();
    for node in &per_node {
        for commodity in node {
            if commodity.len() >= 2 {
                gadgets.push(sorted_unique(commodity.iter().copied()));
            }
        }
    }
    for a in arcs {
        gadgets.push(sorted_unique([a.x1, a.chain[0], a.chain[1]]));
    }
    gadgets.retain(|g| g.len() >= 2);
    gadgets
}

fn gadget_members(
    g: &[u32],
    spin_chain: &BTreeMap<u32, &[u32]>,
    want_pairs: bool,
    pair_units: &mut BTreeSet<Vec<u32>>,
) -> Vec<Vec<u32>> {
    let mut atoms: Vec<Vec<u32>> = Vec::new();
    let mut seen: BTreeSet<Vec<u32>> = BTreeSet::new();
    for &x in g {
        let unit = spin_chain.get(&x).map_or_else(|| vec![x], |c| c.to_vec());
        if seen.insert(unit.clone()) {
            atoms.push(unit);
        }
    }
    let mut members = atoms.clone();
    if want_pairs {
        for (i, a) in atoms.iter().enumerate() {
            for b in &atoms[i + 1..] {
                let pair = sorted_unique(a.iter().chain(b).copied());
                pair_units.insert(pair.clone());
                members.push(pair);
            }
        }
    }
    members
}

fn order_units(set: BTreeSet<Vec<u32>>) -> Vec<Vec<u32>> {
    let mut list: Vec<Vec<u32>> = set.into_iter().collect();
    list.sort_by(|a, b| (a.len(), a).cmp(&(b.len(), b)));
    list
}

struct BuiltUnits {
    units: Vec<Vec<u32>>,
    n_starts: usize,
    gadget_units: Vec<Vec<Vec<u32>>>,
}

fn build_units(n: usize, arcs: &[ArcMap], gadgets: &[Vec<u32>]) -> BuiltUnits {
    let chains: BTreeSet<Vec<u32>> = arcs
        .iter()
        .map(|a| sorted_unique(a.chain.iter().copied()))
        .collect();
    // The atoms of a gadget are its spins that sit in no chain, and the
    // chains that touch it.
    let mut spin_chain: BTreeMap<u32, &[u32]> = BTreeMap::new();
    for chain in &chains {
        for &x in chain {
            spin_chain.insert(x, chain.as_slice());
        }
    }
    let mut units: BTreeSet<Vec<u32>> = (0..n)
        .map(|i| vec![u32::try_from(i).unwrap_or(u32::MAX)])
        .collect();
    units.extend(chains.iter().cloned());
    let want_pairs: usize = gadgets.iter().map(|g| g.len() * (g.len() - 1) / 2).sum();
    let want_pairs = want_pairs <= PAIR_CAP;
    let mut pair_units: BTreeSet<Vec<u32>> = BTreeSet::new();
    let gadget_units: Vec<Vec<Vec<u32>>> = gadgets
        .iter()
        .map(|g| gadget_members(g, &spin_chain, want_pairs, &mut pair_units))
        .collect();
    // Singles and chains first, ordered by size then spins, then the pairs.
    let extra: BTreeSet<Vec<u32>> = pair_units.difference(&units).cloned().collect();
    let mut ordered = order_units(units);
    let n_starts = ordered.len();
    ordered.extend(order_units(extra));
    BuiltUnits {
        units: ordered,
        n_starts,
        gadget_units,
    }
}

fn build_gadget_csr(
    ordered: &[Vec<u32>],
    gadget_units: &[Vec<Vec<u32>>],
) -> (Vec<usize>, Vec<u32>) {
    let index: BTreeMap<&[u32], u32> = ordered
        .iter()
        .enumerate()
        .map(|(k, u)| (u.as_slice(), u32::try_from(k).unwrap_or(u32::MAX)))
        .collect();
    let mut links: BTreeSet<(u32, u32)> = BTreeSet::new();
    for members in gadget_units {
        let ids: BTreeSet<u32> = members
            .iter()
            .filter_map(|u| index.get(u.as_slice()).copied())
            .collect();
        if ids.len() < 2 {
            continue;
        }
        for &a in &ids {
            for &b in &ids {
                if a != b {
                    links.insert((a, b));
                }
            }
        }
    }
    let mut gm_ptr = vec![0_usize; ordered.len() + 1];
    for &(a, _) in &links {
        gm_ptr[a as usize + 1] += 1;
    }
    for k in 0..ordered.len() {
        gm_ptr[k + 1] += gm_ptr[k];
    }
    let gm_idx = links.iter().map(|&(_, b)| b).collect();
    (gm_ptr, gm_idx)
}

impl Structure {
    /// The structure of `arcs` over `n` spins, as `gadgets.extract` reads the
    /// routing cell.
    ///
    /// The commodity 1 spins and the commodity 2 chain spins of every arc
    /// that ends at a node make one gadget per node and commodity. Each arc
    /// makes a gadget of its three spins, and each chain a unit.
    ///
    /// # Errors
    ///
    /// [`GadgetError`] for no arcs, a self-loop, a spin outside the model, a
    /// chain of one spin, or a spin that two roles share. A spin that no arc
    /// maps stays a single-spin unit: [`check_spin_cover`] rejects it for an
    /// instance.
    pub fn extract(n: usize, arcs: &[ArcMap]) -> Result<Self, GadgetError> {
        let nodes = validate_arcs(n, arcs)?;
        let gadgets = collect_gadgets(nodes, arcs);
        let built = build_units(n, arcs, &gadgets);
        let (gm_ptr, gm_idx) = build_gadget_csr(&built.units, &built.gadget_units);
        Ok(Self {
            units: built.units,
            gadgets,
            n_starts: built.n_starts,
            gm_ptr,
            gm_idx,
        })
    }
}

/// Check that the arcs map every spin of an `n`-spin model once.
///
/// # Errors
///
/// [`GadgetError::SpinCount`] when three spins per arc do not make `n`. The
/// roles of the spins are checked by [`Structure::extract`].
pub fn check_spin_cover(n: usize, arcs: &[ArcMap]) -> Result<(), GadgetError> {
    let mapped = 3 * arcs.len();
    if mapped == n {
        Ok(())
    } else {
        Err(GadgetError::SpinCount { mapped, spins: n })
    }
}

fn sorted_unique(items: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let set: BTreeSet<u32> = items.into_iter().collect();
    set.into_iter().collect()
}

/// The direct constraint check of a state: arcs where both commodities run,
/// nodes and commodities whose balance differs from the supply, the arcs each
/// commodity uses, and broken chains. This validates the instance and the
/// state, and never reads an energy.
///
/// # Errors
///
/// [`GadgetError::Invalid`] when `params` or `instance` fail the routing
/// validation, or `spins` does not hold one `1` or `-1` per node.
pub fn check_routing(
    params: &[u8],
    instance: &Instance,
    spins: &[i8],
) -> Result<RoutingDefects, GadgetError> {
    let params = Params::parse(ROUTING_SCHEMA, params).map_err(|_| GadgetError::Invalid)?;
    routing_defects(&params, instance, spins).ok_or(GadgetError::Invalid)
}

/// Whether `defects` show a feasible routing: no capacity conflict, no
/// conservation violation, and no broken chain.
#[must_use]
pub fn is_feasible(defects: &RoutingDefects) -> bool {
    defects.capacity_conflicts == 0
        && defects.conservation_violations == 0
        && defects.broken_chains == 0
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
        fn parse_arc_never_panics_on_arbitrary_bytes(
            payload in prop::collection::vec(any::<u8>(), 0..64),
            at in 0usize..64,
            arc in 0usize..8,
            nodes in 0usize..16,
        ) {
            let _ = parse_arc(&payload, at, arc, nodes);
        }

        #[test]
        fn parse_arc_round_trips_valid_record(
            nodes in 1usize..=64,
            tail_raw in 0usize..64,
            head_raw in 0usize..64,
            x1 in any::<u32>(),
            c0 in any::<u32>(),
            c1 in any::<u32>(),
        ) {
            let tail = (tail_raw % nodes) as u32;
            let head = (head_raw % nodes) as u32;
            let mut payload = Vec::with_capacity(20);
            for word in [tail, head, x1, c0, c1] {
                payload.extend_from_slice(&word.to_le_bytes());
            }
            let got = parse_arc(&payload, 0, 0, nodes).expect("valid arc record");
            prop_assert_eq!(got.tail, tail);
            prop_assert_eq!(got.head, head);
            prop_assert_eq!(got.x1, x1);
            prop_assert_eq!(got.chain, [c0, c1]);
        }
    }
}
