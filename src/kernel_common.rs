//! Kernel primitives shared by the CPU annealing and Gibbs kernels.
//!
//! The CSR adjacency ([`CpuGraph`]), the beta schedule builders, the local
//! field helpers, and the sweep sit-out draw live here so that
//! `sampler_core`, `sa_int`, `gibbs_parallel`, and `coloring` can share them
//! without depending on one another. This module imports no sibling kernel.

use quip_solver_core::beta::default_ising_beta_range;
use quip_solver_core::{BetaLadder, BetaSchedule, IsingGraph, SampleParams};
use rand::rngs::SmallRng;
use rand::Rng;

/// Per-variable neighbor lists in CSR layout for O(degree) local fields.
///
/// A flat CSR (`nbr_start` offsets into contiguous `nbr_node`/`nbr_coup`)
/// keeps each variable's neighbors cache-local in the annealing hot loop,
/// unlike a `Vec<Vec<_>>` whose rows are scattered heap allocations.
///
/// Built from the base [`IsingGraph`] with the same defensive posture as
/// `energy_milli`: edges out of range for `h.len()` are skipped, self-loops
/// `(u, u)` are skipped (they would pollute `heff[u]` with `u`'s own spin and
/// break the ΔE formula), and couplings shorter than the edge list are treated
/// as 0.
pub(crate) struct CpuGraph {
    pub(crate) h: Vec<f64>,
    /// CSR row offsets, length `n + 1`.
    pub(crate) nbr_start: Vec<u32>,
    /// Flattened neighbor node ids.
    pub(crate) nbr_node: Vec<u32>,
    /// Flattened couplings, parallel to `nbr_node`.
    pub(crate) nbr_coup: Vec<f64>,
}

impl From<&IsingGraph> for CpuGraph {
    fn from(g: &IsingGraph) -> Self {
        let n = g.h.len();
        let mut deg = vec![0u32; n];
        for &(u, v) in g.edges.iter() {
            // Range guard + self-loop skip: a self-loop double-increments deg[u]
            // and inserts `u` into its own neighbor list, so effective_field(u)
            // would include u's own spin and apply_field_delta would mutate
            // heff[u], breaking the ΔE = -2 s heff premise (own field excludes
            // own spin). energy_milli scores self-loops as a constant (s_u^2=1),
            // so dropping them does not change reported energies.
            if u >= n || v >= n || u == v {
                continue;
            }
            deg[u] += 1;
            deg[v] += 1;
        }
        let mut nbr_start = vec![0u32; n + 1];
        for i in 0..n {
            nbr_start[i + 1] = nbr_start[i] + deg[i];
        }
        let total = nbr_start[n] as usize;
        let mut nbr_node = vec![0u32; total];
        let mut nbr_coup = vec![0.0f64; total];
        let mut cursor: Vec<u32> = nbr_start[..n].to_vec();
        for (k, &(u, v)) in g.edges.iter().enumerate() {
            if u >= n || v >= n || u == v {
                continue;
            }
            let coup = g.j.get(k).copied().unwrap_or(0.0);
            let pu = cursor[u] as usize;
            nbr_node[pu] = v as u32;
            nbr_coup[pu] = coup;
            cursor[u] += 1;
            let pv = cursor[v] as usize;
            nbr_node[pv] = u as u32;
            nbr_coup[pv] = coup;
            cursor[v] += 1;
        }
        Self {
            h: g.h.clone(),
            nbr_start,
            nbr_node,
            nbr_coup,
        }
    }
}

impl CpuGraph {
    /// Linear bias at `var`.
    #[inline]
    pub(crate) fn bias(&self, var: usize) -> f64 {
        self.h[var]
    }

    pub(crate) fn num_nodes(&self) -> usize {
        self.h.len()
    }

    /// `(neighbor_ids, couplings)` slices for `var`.
    #[inline]
    pub(crate) fn neighbors(&self, var: usize) -> (&[u32], &[f64]) {
        let s = self.nbr_start[var] as usize;
        let e = self.nbr_start[var + 1] as usize;
        (&self.nbr_node[s..e], &self.nbr_coup[s..e])
    }
}

/// The per-rung count, capped by a positive total sweep budget.
///
/// Zero sweeps keep the legacy `max(1)` count for protocol compatibility.
pub(crate) fn effective_sweeps_per_beta(num_sweeps: usize, sweeps_per_beta: usize) -> usize {
    let sweeps_per_beta = sweeps_per_beta.max(1);
    if num_sweeps == 0 {
        sweeps_per_beta
    } else {
        sweeps_per_beta.min(num_sweeps)
    }
}

/// Beta schedule for one sample request (f64 for CPU precision), of the kind
/// `params.schedule` names.
pub(crate) fn build_beta_schedule(graph: &IsingGraph, params: &SampleParams) -> Vec<f64> {
    let sweeps_per = effective_sweeps_per_beta(params.num_sweeps, params.sweeps_per_beta);
    let num_betas = (params.num_sweeps / sweeps_per).max(1);
    let (hot, cold) = params
        .beta_range
        .unwrap_or_else(|| default_ising_beta_range(graph));
    params.schedule.build(hot, cold, num_betas)
}

/// The beta ladder [`build_beta_schedule`] builds for `params`, packaged for
/// [`quip_solver_core::Sampler::beta_ladder`].
pub(crate) fn beta_ladder(graph: &IsingGraph, params: &SampleParams) -> BetaLadder {
    BetaLadder {
        kind: params.schedule,
        betas: build_beta_schedule(graph, params),
    }
}

/// Beta schedule for a seeded run: the same ladder, entered part of the way up.
///
/// A seeded anneal that starts at the hot end forgets its seed, because a hot
/// sweep accepts almost every flip. `start_beta` replaces the hot end. With no
/// value it is the middle rung of the cold run's ladder: the geometric midpoint
/// of the range for a geometric ladder, the arithmetic one for a linear ladder.
/// The cold end never drops below the start, so the ladder cannot run
/// backwards.
pub(crate) fn build_seeded_beta_schedule(
    graph: &IsingGraph,
    params: &SampleParams,
    start_beta: Option<f64>,
) -> Vec<f64> {
    let sweeps_per = effective_sweeps_per_beta(params.num_sweeps, params.sweeps_per_beta);
    let num_betas = (params.num_sweeps / sweeps_per).max(1);
    let (hot, cold) = params
        .beta_range
        .unwrap_or_else(|| default_ising_beta_range(graph));
    let start = start_beta.unwrap_or_else(|| match params.schedule {
        BetaSchedule::Geometric => (hot * cold).sqrt(),
        BetaSchedule::Linear => (hot + cold) / 2.0,
    });
    params.schedule.build(start, cold.max(start), num_betas)
}

pub(crate) fn spin_sign(s: i8) -> f64 {
    if s > 0 {
        1.0
    } else {
        -1.0
    }
}

/// Local field `h_i + Σ_j J_ij s_j` (full recompute; used once to seed the
/// incremental `heff` cache).
pub(crate) fn effective_field(var: usize, spins: &[i8], graph: &CpuGraph) -> f64 {
    let mut heff = graph.h[var];
    let (nodes, coups) = graph.neighbors(var);
    for i in 0..nodes.len() {
        heff += coups[i] * spin_sign(spins[nodes[i] as usize]);
    }
    heff
}

/// Propagate a spin change at `var` (sign delta `ds`) into its neighbors' cached
/// effective fields. `var`'s own field is unaffected (it excludes its own spin).
#[inline]
pub(crate) fn apply_field_delta(graph: &CpuGraph, heff: &mut [f64], var: usize, ds: f64) {
    let (nodes, coups) = graph.neighbors(var);
    for i in 0..nodes.len() {
        heff[nodes[i] as usize] += coups[i] * ds;
    }
}

pub(crate) fn random_spins(n: usize, rng: &mut SmallRng) -> Vec<i8> {
    (0..n)
        .map(|_| if rng.gen::<bool>() { 1i8 } else { -1i8 })
        .collect()
}

/// The value that makes a sweep leave no node out. It matches no node index.
pub(crate) const NO_SIT_OUT: usize = usize::MAX;

/// The two runs of nodes a sweep visits, in order: `0..n` without `skip`.
///
/// Splitting the sweep here keeps the per-node loops free of a comparison
/// against `skip`. [`NO_SIT_OUT`] gives the whole of `0..n` and an empty run.
#[inline]
pub(crate) fn around(n: usize, skip: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let end = skip.min(n);
    (0..end, end.saturating_add(1)..n)
}

/// The node one sweep leaves out, uniform over `0..n`.
///
/// Flat moves (`ΔE = 0`) are always accepted and a sweep visits the nodes in
/// index order. If every sweep visited every node, each sweep would shift
/// every domain wall of a zero-field chain one site the same way and no two
/// walls would ever meet. A wall that reaches the node left out stays where
/// it is for that sweep, and the wall behind it catches up.
///
/// The last sweep of a read leaves none out, so every node is settled at the
/// coldest rung and a one-sweep anneal still visits every node. The callers
/// apply that; the draw is made for every sweep either way.
///
/// Costs one draw per sweep. The scalar kernels draw it at the same point so
/// their random streams stay aligned.
#[inline]
pub(crate) fn sweep_sit_out(n: usize, rng: &mut SmallRng) -> usize {
    sit_out_from_draw(n, rng.gen::<u64>())
}

/// Map a uniform 64-bit draw onto the node in `0..n` that sits a sweep out,
/// by taking the high half of the 128-bit product.
///
/// A model of fewer than two nodes leaves none out: its only node has no
/// neighbor to wait for, and skipping it every sweep would return its random
/// start. The result is then [`NO_SIT_OUT`].
#[inline]
pub(crate) fn sit_out_from_draw(n: usize, draw: u64) -> usize {
    if n < 2 {
        return NO_SIT_OUT;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the high half of draw * n is below n, which is a usize"
    )]
    {
        ((u128::from(draw) * n as u128) >> 64) as usize
    }
}

/// Per-read RNG seed derivation shared across annealing, Gibbs, SB, and tensor
/// kernels so benchmarks can pair kernels on the same job and seed.
///
/// Seed `0` still diversifies across reads via `read_idx`.
#[inline]
pub(crate) const fn read_seed(base: u64, read_idx: usize) -> u64 {
    base.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(read_idx as u64)
        .wrapping_add(1)
}

/// Non-zero xorshift64 state substituted when a caller supplies seed `0`.
pub(crate) const XORSHIFT64_ZERO_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Advance a 64-bit xorshift state with shifts `(13, 7, 17)` and return the new
/// state.
#[inline]
pub(crate) fn xorshift64_next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Marker returned when a cancel checkpoint fires mid-attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SampleCancelled;

#[cfg(test)]
mod tests {
    use super::*;

    fn params_with(
        schedule: BetaSchedule,
        num_sweeps: usize,
        sweeps_per_beta: usize,
        beta_range: Option<(f64, f64)>,
    ) -> SampleParams {
        SampleParams {
            num_reads: 1,
            num_sweeps,
            sweeps_per_beta,
            beta_range,
            schedule,
            seed: 0,
            ..Default::default()
        }
    }

    #[test]
    fn cpu_graph_skips_self_loops_out_of_range_edges_and_defaults_short_j() {
        let empty = CpuGraph::from(&IsingGraph::new(vec![], vec![1.0], vec![(0, 0)]));
        assert_eq!(empty.num_nodes(), 0);
        assert_eq!(empty.nbr_start, vec![0]);

        let g = CpuGraph::from(&IsingGraph::new(
            vec![0.5, -0.25, 1.0],
            vec![9.0, 9.0, 9.0, 2.0],
            vec![
                (0, 0), // self-loop: skipped
                (0, 3), // out-of-range v: skipped
                (4, 1), // out-of-range u: skipped
                (0, 1), // valid, j = 2.0
                (1, 2), // valid, past end of j -> 0.0
            ],
        ));
        assert_eq!(g.num_nodes(), 3);
        assert!((g.bias(0) - 0.5).abs() < 1e-15);
        assert_eq!(g.neighbors(0), (&[1u32][..], &[2.0][..]));
        assert_eq!(g.neighbors(1), (&[0u32, 2u32][..], &[2.0, 0.0][..]));
        assert_eq!(g.neighbors(2), (&[1u32][..], &[0.0][..]));
    }

    #[test]
    fn effective_sweeps_per_beta_clamps_to_positive_budget() {
        assert_eq!(effective_sweeps_per_beta(0, 0), 1);
        assert_eq!(effective_sweeps_per_beta(0, 5), 5);
        assert_eq!(effective_sweeps_per_beta(10, 0), 1);
        assert_eq!(effective_sweeps_per_beta(10, 25), 10);
        assert_eq!(effective_sweeps_per_beta(10, 4), 4);
    }

    #[test]
    fn seeded_beta_schedule_uses_schedule_midpoint_and_clamps_cold_end() {
        let g = IsingGraph::new(vec![1.0, -1.0], vec![1.0], vec![(0, 1)]);
        let geom_params = params_with(BetaSchedule::Geometric, 4, 1, Some((1.0, 9.0)));
        let geom = build_seeded_beta_schedule(&g, &geom_params, None);
        assert_eq!(geom.len(), 4);
        assert!((geom[0] - 3.0).abs() < 1e-12);
        assert!((geom[3] - 9.0).abs() < 1e-12);

        let lin_params = params_with(BetaSchedule::Linear, 4, 1, Some((1.0, 9.0)));
        let lin = build_seeded_beta_schedule(&g, &lin_params, None);
        assert_eq!(lin.len(), 4);
        assert!((lin[0] - 5.0).abs() < 1e-12);
        assert!((lin[3] - 9.0).abs() < 1e-12);

        // start_beta > cold clamps cold up to start so the ladder never runs backwards.
        let clamped = build_seeded_beta_schedule(&g, &lin_params, Some(12.0));
        assert!(clamped.iter().all(|&b| (b - 12.0).abs() < 1e-12));
    }

    #[test]
    fn effective_field_and_apply_field_delta_stay_consistent() {
        let g = CpuGraph::from(&IsingGraph::new(
            vec![0.5, -1.0, 0.25],
            vec![2.0, -3.0],
            vec![(0, 1), (1, 2)],
        ));
        let mut spins = vec![1i8, -1, 1];
        let mut heff: Vec<f64> = (0..3).map(|i| effective_field(i, &spins, &g)).collect();
        assert!((heff[0] - (0.5 - 2.0)).abs() < 1e-15);
        assert!((heff[1] - (-1.0 + 2.0 - 3.0)).abs() < 1e-15);
        assert!((heff[2] - (0.25 + 3.0)).abs() < 1e-15);

        // Flip node 1 from -1 to +1 (ds = +2.0).
        spins[1] = 1;
        apply_field_delta(&g, &mut heff, 1, 2.0);
        for (i, &cached) in heff.iter().enumerate() {
            let direct = effective_field(i, &spins, &g);
            assert!((cached - direct).abs() < 1e-15);
        }
    }

    #[test]
    fn around_splits_range_and_handles_no_sit_out() {
        assert_eq!(around(5, 2), (0..2, 3..5));
        assert_eq!(around(5, 0), (0..0, 1..5));
        assert_eq!(around(5, 4), (0..4, 5..5));
        let (first, second) = around(5, NO_SIT_OUT);
        assert_eq!(first, 0..5);
        assert!(second.is_empty());
        let (first, second) = around(0, NO_SIT_OUT);
        assert!(first.is_empty());
        assert!(second.is_empty());
    }

    #[test]
    fn sit_out_from_draw_handles_small_n_and_extremes() {
        assert_eq!(sit_out_from_draw(0, 12345), NO_SIT_OUT);
        assert_eq!(sit_out_from_draw(1, 12345), NO_SIT_OUT);
        assert_eq!(sit_out_from_draw(2, 0), 0);
        assert_eq!(sit_out_from_draw(2, u64::MAX), 1);
        assert_eq!(sit_out_from_draw(10, 0), 0);
        assert_eq!(sit_out_from_draw(10, u64::MAX), 9);
    }

    #[test]
    fn read_seed_diversifies_zero_base_and_xorshift64_matches_known_step() {
        assert_eq!(read_seed(0, 0), 1);
        assert_eq!(read_seed(0, 1), 2);
        assert_ne!(read_seed(7, 0), read_seed(7, 1));

        let mut state = XORSHIFT64_ZERO_SEED;
        let first = xorshift64_next(&mut state);
        assert_eq!(first, state);
        let mut expected = XORSHIFT64_ZERO_SEED;
        expected ^= expected << 13;
        expected ^= expected >> 7;
        expected ^= expected << 17;
        assert_eq!(first, expected);
    }
}
