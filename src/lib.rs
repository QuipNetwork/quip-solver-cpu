//! CPU Ising samplers.
//!
//! Three binaries share this library:
//! - `quip-cpu-sa` — neal-style geometric SA (Metropolis)
//! - `quip-cpu-gibbs` — heat-bath single-site Gibbs over the same ladder
//! - `quip-cpu-sb` — discrete Simulated Bifurcation
//!
//! The coordinator session loop lives in `quip-solver-core`; this crate provides
//! the [`CpuSampler`] and [`SbSampler`] backends and the three binaries. All of
//! them stream jobs through one shared pump, so cancellation and panic
//! propagation cannot drift between them.

pub mod bench;
mod coloring;
mod cpu_config;
pub mod families;
pub mod flatiron;
pub mod flatiron_sampler;
pub mod gibbs_parallel;
mod kernel_common;
mod knee_sa;
pub mod mps;
pub mod mps_sampler;
pub mod postprocess;
mod pump;
pub mod research;
mod sa_int;
mod sa_msc;
mod sa_msc_f64;
pub mod sa_sampler;
pub mod sampler_core;
pub mod sb_core;
pub mod sb_ggsb;
pub mod sb_sampler;
pub mod sb_sbqa;
pub mod sb_tesb;
mod spin_barrier;

pub use families::dimer_weighted_sampler::{
    DimerSampler, CPU_DIMER_IDENTITY, DIMER_METHOD, DIMER_SOLVER_ID,
};
pub use families::dipolar_sampler::{DipolarSampler, CPU_DIPOLAR_IDENTITY, DIPOLAR_SOLVER_ID};
pub use families::flow_loops_sampler::{
    FlowLoopsSampler, CPU_FLOW_LOOPS_IDENTITY, FLOW_LOOPS_SOLVER_ID,
};
pub use families::flow_sampler::{FlowSampler, CPU_FLOW_IDENTITY, FLOW_SOLVER_ID};
pub use families::ice_sat_sampler::{IceSatSampler, CPU_ICE_SAT_IDENTITY, ICE_SAT_SOLVER_ID};
pub use families::otsuka_sampler::{OtsukaSampler, CPU_OTSUKA_IDENTITY, OTSUKA_SOLVER_ID};
pub use families::routing_sampler::{
    solve_instance as solve_routing_instance, RoutingSampler, CPU_ROUTING_IDENTITY,
    ROUTING_SOLVER_ID,
};
pub use flatiron::{sample_ising_flatiron, FlatironConfig};
pub use flatiron_sampler::{FlatironSampler, CPU_FLATIRON_IDENTITY};
pub use gibbs_parallel::{ConfigError, GibbsConfig, GibbsParallelism};
pub use knee_sa::{SaSchedule, SaScheduleConfig};
pub use mps::{sample_ising_mps, InitMode, MpsConfig};
pub use mps_sampler::{MpsSampler, CPU_MFA_IDENTITY, CPU_MPS_IDENTITY};
pub use postprocess::gadget_repair_sampler::{
    GadgetRepairSampler, CPU_GADGET_REPAIR_IDENTITY, GADGET_REPAIR_SOLVER_ID,
};
pub use postprocess::pair_worm_sampler::{
    PairWormSampler, CPU_PAIR_WORM_IDENTITY, PAIR_WORM_SOLVER_ID,
};
pub use postprocess::sampler::{GreedySampler, CPU_GREEDY_IDENTITY, GREEDY_SOLVER_ID};
pub use postprocess::tile_worm_sampler::{
    TileWormSampler, CPU_TILE_WORM_IDENTITY, TILE_WORM_SOLVER_ID,
};
pub use quip_solver_core::{Algorithm, IsingGraph, SampleParams, Sampler, SamplerResult};
pub use research::{
    sample_research, ResearchError, ResearchKernel, ResearchMetadata, ResearchSamples,
};
pub use sa_sampler::{
    SaSampler, SaVariant, SeedError, SeededStart, CPU_FSA_IDENTITY, CPU_MSA_IDENTITY,
};
pub use sampler_core::sample_ising;
pub use sb_core::{
    sample_sb, sample_sb_with_workers, Coupling, SbVariant, BSB, DSB, EDGE_OF_CHAOS_CONTROL, GBSB,
    GDSB, HBSB, HDSB,
};
pub use sb_ggsb::{sample_ggsb, GgsbConfig};
pub use sb_sampler::{
    SbSampler, CPU_BSB_IDENTITY, CPU_GBSB_IDENTITY, CPU_GDSB_IDENTITY, CPU_GGDSB_IDENTITY,
    CPU_HBSB_IDENTITY, CPU_HDSB_IDENTITY, CPU_SBQA_IDENTITY, CPU_SB_IDENTITY, CPU_TEDSB_IDENTITY,
};
pub use sb_sbqa::{sample_sbqa, SbqaConfig};
pub use sb_tesb::{sample_tesb, TesbConfig};

pub(crate) use cpu_config::{
    apply_num_cpus_or_reject, check_sample_size, core_budget, default_declared_stream_width,
    host_parallelism, CPU_ADAPT, DEFAULT_MAX_EDGES, DEFAULT_MAX_NODES, F64_LIMITS, LINEAR_ONLY,
    STREAMING_LINEAR,
};
pub(crate) use pump::{run_job_pump, run_stream_pump, StreamKernelError};

use quip_solver_core::{BackendIdentity, CancelToken, SampleError, StreamJob, StreamResult};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, RwLock};

/// Backend identity for `quip-cpu-sa`.
pub const CPU_SA_IDENTITY: BackendIdentity = BackendIdentity {
    backend: quip_proto::v1::Backend::Cpu,
    algorithm: quip_proto::v1::Algorithm::Sa,
    max_nodes: DEFAULT_MAX_NODES,
    max_edges: DEFAULT_MAX_EDGES,
    // A real multi-lane `sample_stream` override; no utilization governor.
    features: STREAMING_LINEAR,
    adapt: CPU_ADAPT,
    limits: F64_LIMITS,
};

/// Backend identity for `quip-cpu-gibbs`.
pub const CPU_GIBBS_IDENTITY: BackendIdentity = BackendIdentity {
    backend: quip_proto::v1::Backend::Cpu,
    algorithm: quip_proto::v1::Algorithm::Gibbs,
    max_nodes: DEFAULT_MAX_NODES,
    max_edges: DEFAULT_MAX_EDGES,
    // Same capability set as `CPU_SA_IDENTITY`.
    features: STREAMING_LINEAR,
    adapt: CPU_ADAPT,
    limits: F64_LIMITS,
};

/// CPU sampler backend. No device, no governor, uncapped reads.
#[derive(Debug, Clone)]
pub struct CpuSampler {
    algorithm: Algorithm,
    gibbs: GibbsConfig,
    /// Present only when the SA binary opts into schedule configuration.
    /// Wrapped in `Arc<RwLock<_>>` because `Sampler::apply_config` mutates the
    /// schedule through `&self` and cloned samplers share the live cell across
    /// threads.
    sa: Option<Arc<RwLock<SaScheduleConfig>>>,
    /// 0 means use host parallelism.
    num_cpus: Arc<AtomicUsize>,
}

impl CpuSampler {
    /// Create a CPU sampler for `algorithm` (SA or Gibbs).
    ///
    /// # Examples
    ///
    /// ```
    /// use quip_solver_cpu::{Algorithm, CpuSampler, IsingGraph, SampleParams};
    /// use quip_solver_core::{SampleError, Sampler};
    ///
    /// # fn main() -> Result<(), SampleError> {
    /// let sampler = CpuSampler::new(Algorithm::Sa);
    /// let graph = IsingGraph::new(vec![0.0, 0.0], vec![-1.0], vec![(0, 1)]);
    /// let params = SampleParams {
    ///     num_reads: 2,
    ///     num_sweeps: 16,
    ///     seed: 1,
    ///     ..Default::default()
    /// };
    /// let results = sampler.sample(&graph, &params)?;
    /// assert_eq!(results.len(), 2);
    /// assert!(results.iter().all(|r| r.spins.iter().all(|&s| s == 1 || s == -1)));
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(algorithm: Algorithm) -> Self {
        Self {
            algorithm,
            gibbs: GibbsConfig::default(),
            sa: None,
            num_cpus: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Replace the chromatic Gibbs settings. Ignored by the SA path.
    ///
    /// Validate the configuration before calling this. The sampler cannot
    /// refuse a bad worker count once a job is in flight, so the binary checks
    /// it at startup and exits with a configuration error instead.
    pub fn with_gibbs_config(self, gibbs: GibbsConfig) -> Self {
        Self { gibbs, ..self }
    }

    /// Enable cpu-sa schedule selection. Validate CLI settings before calling.
    /// Other binaries keep their existing behavior by leaving this unset.
    pub fn with_sa_config(self, config: SaScheduleConfig) -> Self {
        Self {
            sa: Some(Arc::new(RwLock::new(config))),
            ..self
        }
    }

    fn knee_config(&self) -> Option<SaScheduleConfig> {
        if self.algorithm != Algorithm::Sa {
            return None;
        }
        let config = self.sa.as_ref()?.read().unwrap_or_else(|e| e.into_inner());
        (config.schedule == SaSchedule::Knee).then(|| config.clone())
    }

    fn core_budget(&self) -> usize {
        core_budget(&self.num_cpus)
    }
}

impl Sampler for CpuSampler {
    fn sample(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        check_sample_size(graph.h.len(), graph.edges.len())?;
        if self.algorithm == Algorithm::Gibbs {
            // A colour budget the graph cannot meet is a size bound: an
            // identical job (same graph) fails again identically, which is
            // what Capacity means.
            return gibbs_parallel::sample_gibbs_with(graph, params, &self.gibbs)
                .map_err(|_| SampleError::Capacity);
        }
        if let Some(config) = self.knee_config() {
            return Ok(knee_sa::sample(graph, params, &config, None).unwrap_or_default());
        }
        Ok(sample_ising(graph, params, self.algorithm))
    }

    fn beta_ladder(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Option<quip_solver_core::BetaLadder> {
        if let Some(config) = self.knee_config() {
            return Some(quip_solver_core::BetaLadder {
                kind: quip_solver_core::BetaSchedule::Geometric,
                betas: config.wire_betas(params.num_sweeps),
            });
        }
        Some(kernel_common::beta_ladder(graph, params))
    }

    /// Models to run concurrently.
    ///
    /// SA reads are sequential and cache-local, so one model per core is right:
    /// fanning a single model's reads across cores bounced the shared arrays'
    /// cache lines and measured slower. Chromatic Gibbs already spends
    /// `gibbs.workers` cores inside one model, so it runs proportionally fewer
    /// models to keep the machine from oversubscribing itself.
    ///
    /// `num_cpus` from `Configure.backend_toml` replaces host parallelism as
    /// this core budget. Absent, the host value is used. A value larger than
    /// the host is clamped.
    fn stream_width(&self) -> usize {
        let cores = self.core_budget();
        if self.algorithm == Algorithm::Gibbs {
            (cores / self.gibbs.workers.max(1)).max(1)
        } else {
            cores
        }
    }

    /// Host parallelism, the same default [`Self::stream_width`] resolves to
    /// before any `num_cpus` override.
    ///
    /// Right for the SA binary, whose live width is the whole core budget.
    /// The Gibbs binary wraps this type in [`GibbsCpuSampler`] to declare its
    /// divided width instead — `--capabilities` runs with no instance, so a
    /// per-algorithm answer needs a type per binary.
    fn declared_stream_width() -> u32 {
        default_declared_stream_width()
    }

    fn apply_config(&self, backend_toml: &str) {
        if let Some(sa) = &self.sa {
            let mut config = sa.write().unwrap_or_else(|e| e.into_inner());
            match config.resolve(backend_toml) {
                Ok(resolved) => *config = resolved,
                Err(error) => cpu_config::reject_config(&error),
            }
        }
        apply_num_cpus_or_reject(&self.num_cpus, backend_toml);
    }

    fn sample_stream(
        &self,
        jobs: tokio::sync::mpsc::Receiver<StreamJob>,
        out: tokio::sync::mpsc::Sender<StreamResult>,
        cancel: CancelToken,
    ) {
        let algorithm = self.algorithm;
        let gibbs = self.gibbs;
        let knee = self.knee_config();
        run_stream_pump(
            || self.stream_width(),
            move |g, p, token, watermark| {
                if algorithm == Algorithm::Gibbs {
                    // Same mapping as `sample`: a colour budget the graph
                    // cannot meet is a size bound (`Capacity`), not an empty
                    // completion the coordinator would count as a served job.
                    gibbs_parallel::sample_gibbs_with(g, p, &gibbs)
                        .map_err(|_| StreamKernelError::Reject(SampleError::Capacity))
                } else if let Some(config) = &knee {
                    knee_sa::sample(g, p, config, Some((token, watermark)))
                        .map_err(|_| StreamKernelError::Cancelled)
                } else {
                    sampler_core::sample_ising_cancellable(
                        g,
                        p,
                        algorithm,
                        Some((token, watermark)),
                    )
                    .map_err(|_| StreamKernelError::Cancelled)
                }
            },
            jobs,
            out,
            &cancel,
        );
    }
}

/// `quip-cpu-gibbs`'s sampler type: a [`CpuSampler`] that declares the
/// Gibbs-shaped stream width.
///
/// [`Sampler::declared_stream_width`] is associated — `--capabilities`
/// answers it with no instance — so a width that differs per algorithm needs
/// a type per binary. This wrapper divides host parallelism by the default
/// worker count the same way the live [`CpuSampler::stream_width`] does for
/// Gibbs. A `gibbs_workers` or `num_cpus` override still moves the live
/// width, and the session then logs the designed misdeclaration signal.
///
/// Delegation covers exactly the methods `CpuSampler` overrides (`sample`,
/// `beta_ladder`, `stream_width`, `apply_config`, `sample_stream`); a new
/// override on `CpuSampler` needs a matching delegation here.
///
/// # Examples
///
/// ```
/// use quip_solver_cpu::{Algorithm, CpuSampler, GibbsCpuSampler, IsingGraph, SampleParams};
/// use quip_solver_core::{SampleError, Sampler};
///
/// # fn main() -> Result<(), SampleError> {
/// let sampler = GibbsCpuSampler(CpuSampler::new(Algorithm::Gibbs));
/// let graph = IsingGraph::new(vec![0.0, 0.0], vec![-1.0], vec![(0, 1)]);
/// let params = SampleParams {
///     num_reads: 2,
///     num_sweeps: 16,
///     seed: 1,
///     ..Default::default()
/// };
/// let results = sampler.sample(&graph, &params)?;
/// assert_eq!(results.len(), 2);
/// assert!(results.iter().all(|r| r.spins.iter().all(|&s| s == 1 || s == -1)));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct GibbsCpuSampler(
    /// The wrapped sampler, constructed with [`Algorithm::Gibbs`].
    pub CpuSampler,
);

impl Sampler for GibbsCpuSampler {
    fn sample(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.0.sample(graph, params)
    }

    fn beta_ladder(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Option<quip_solver_core::BetaLadder> {
        self.0.beta_ladder(graph, params)
    }

    fn stream_width(&self) -> usize {
        self.0.stream_width()
    }

    /// One model per default-`gibbs.workers` group of cores: the value
    /// [`CpuSampler::stream_width`] resolves to for Gibbs before any
    /// `num_cpus` or `gibbs_workers` override.
    fn declared_stream_width() -> u32 {
        let width = (host_parallelism() / gibbs_parallel::DEFAULT_GIBBS_WORKERS).max(1);
        u32::try_from(width).unwrap_or(u32::MAX)
    }

    fn apply_config(&self, backend_toml: &str) {
        self.0.apply_config(backend_toml);
    }

    fn sample_stream(
        &self,
        jobs: tokio::sync::mpsc::Receiver<StreamJob>,
        out: tokio::sync::mpsc::Sender<StreamResult>,
        cancel: CancelToken,
    ) {
        self.0.sample_stream(jobs, out, cancel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler_core::{sample_sa_scalar, ScalarArithmetic};
    use quip_solver_core::{Sampler, StreamJob, StreamOutcome, StreamResult};
    use std::time::Duration;

    fn tiny_ferro() -> IsingGraph {
        IsingGraph::new(vec![0.0, 0.0], vec![-1.0], vec![(0, 1)])
    }

    fn tiny_params(num_reads: usize) -> SampleParams {
        SampleParams {
            num_reads,
            num_sweeps: 16,
            seed: 42,
            ..Default::default()
        }
    }

    /// Every identity states its limits, and lists `linear-schedule` exactly
    /// when its kernel anneals a beta ladder. The Simulated Bifurcation
    /// kernels, the greedy descent, the exact flow baselines, and the flow
    /// loop search have no ladder. The three lists together cover every binary.
    #[test]
    fn every_identity_states_its_schedule_feature_and_limits() {
        let ladder = [
            CPU_SA_IDENTITY,
            CPU_GIBBS_IDENTITY,
            CPU_FSA_IDENTITY,
            CPU_MSA_IDENTITY,
            CPU_MPS_IDENTITY,
            CPU_MFA_IDENTITY,
            CPU_FLATIRON_IDENTITY,
            CPU_OTSUKA_IDENTITY,
            CPU_ICE_SAT_IDENTITY,
            CPU_DIMER_IDENTITY,
        ];
        let sb = [
            CPU_SB_IDENTITY,
            CPU_BSB_IDENTITY,
            CPU_HDSB_IDENTITY,
            CPU_HBSB_IDENTITY,
            CPU_GBSB_IDENTITY,
            CPU_GDSB_IDENTITY,
            CPU_TEDSB_IDENTITY,
            CPU_SBQA_IDENTITY,
            CPU_GGDSB_IDENTITY,
        ];
        let descent = [
            CPU_GREEDY_IDENTITY,
            CPU_PAIR_WORM_IDENTITY,
            CPU_FLOW_IDENTITY,
            CPU_TILE_WORM_IDENTITY,
            CPU_GADGET_REPAIR_IDENTITY,
            CPU_ROUTING_IDENTITY,
            CPU_FLOW_LOOPS_IDENTITY,
            CPU_DIPOLAR_IDENTITY,
        ];
        let linear = quip_solver_core::LINEAR_SCHEDULE_FEATURE;
        for id in &ladder {
            assert!(id.features.contains(&linear), "{:?}", id.algorithm);
            assert_eq!(id.limits, F64_LIMITS, "{:?}", id.algorithm);
        }
        for id in &sb {
            assert!(!id.features.contains(&linear), "{:?}", id.algorithm);
            assert_eq!(id.limits, sb_sampler::SB_LIMITS, "{:?}", id.algorithm);
        }
        for id in &descent {
            assert!(!id.features.contains(&linear), "{:?}", id.algorithm);
            assert_eq!(id.limits, F64_LIMITS, "{:?}", id.algorithm);
        }

        let algorithms: std::collections::BTreeSet<_> = ladder
            .iter()
            .chain(&sb)
            .chain(&descent)
            .map(|id| id.algorithm)
            .collect();
        // The bench is a profiling tool, not a solver, so it has no identity.
        let bins = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src/bin"))
            .expect("src/bin")
            .filter(|e| {
                e.as_ref()
                    .map_or(true, |e| e.file_name() != "quip_cpu_bench.rs")
            })
            .count();
        assert_eq!(algorithms.len(), ladder.len() + sb.len() + descent.len());
        assert_eq!(algorithms.len(), bins);
    }

    /// Every sampler that lists `linear-schedule` reports its own beta ladder
    /// through `Sampler::beta_ladder`, matching the requested range and
    /// schedule kind; samplers without a beta ladder report `None`.
    #[test]
    fn linear_schedule_samplers_report_their_beta_ladder() {
        let graph = tiny_ferro();
        let params = SampleParams {
            num_reads: 2,
            num_sweeps: 16,
            sweeps_per_beta: 2,
            beta_range: Some((0.25, 4.0)),
            schedule: quip_solver_core::BetaSchedule::Linear,
            seed: 1,
            ..Default::default()
        };
        let expected = quip_solver_core::BetaLadder::from_params(&graph, &params);
        assert_eq!(expected.kind, quip_solver_core::BetaSchedule::Linear);
        assert_eq!(expected.betas.len(), 8);

        let sa = CpuSampler::new(Algorithm::Sa);
        let gibbs = GibbsCpuSampler(CpuSampler::new(Algorithm::Gibbs));
        let fsa = SaSampler::new(SaVariant::Tabulated);
        let msa = SaSampler::new(SaVariant::MultiSpin);
        let mps = MpsSampler::new(MpsConfig::from_env(8));
        let flatiron = FlatironSampler::new(FlatironConfig::new(8));
        let otsuka = OtsukaSampler::new();
        let ice_sat = IceSatSampler::new(None, None);
        let dimer = DimerSampler::new();

        for (name, got) in [
            ("sa", sa.beta_ladder(&graph, &params)),
            ("gibbs", gibbs.beta_ladder(&graph, &params)),
            ("fsa", fsa.beta_ladder(&graph, &params)),
            ("msa", msa.beta_ladder(&graph, &params)),
            ("mps", mps.beta_ladder(&graph, &params)),
            ("flatiron", flatiron.beta_ladder(&graph, &params)),
            ("otsuka", otsuka.beta_ladder(&graph, &params)),
            ("ice-sat", ice_sat.beta_ladder(&graph, &params)),
            ("dimer", dimer.beta_ladder(&graph, &params)),
        ] {
            let got = got.unwrap_or_else(|| {
                assert_eq!(name, "must report a beta ladder");
                unreachable!()
            });
            assert_eq!(got.kind, expected.kind, "{name}");
            assert_eq!(got.betas, expected.betas, "{name}");
        }

        // Knee SA reports its own piecewise geometric ladder.
        let knee_cfg = SaScheduleConfig {
            schedule: SaSchedule::Knee,
            ..SaScheduleConfig::default()
        };
        let knee = CpuSampler::new(Algorithm::Sa).with_sa_config(knee_cfg.clone());
        let knee_got = knee
            .beta_ladder(&graph, &params)
            .expect("knee SA reports its ladder");
        assert_eq!(knee_got.kind, quip_solver_core::BetaSchedule::Geometric);
        assert_eq!(knee_got.betas, knee_cfg.wire_betas(params.num_sweeps));

        // Tensor-network kernels cap the Trotter phase at MAX_TROTTER_STEPS.
        let long_params = SampleParams {
            num_sweeps: 512,
            ..params.clone()
        };
        let mps_long = mps
            .beta_ladder(&graph, &long_params)
            .expect("mps reports capped ladder");
        assert_eq!(mps_long.betas.len(), 256 / long_params.sweeps_per_beta);
        assert_eq!(flatiron.beta_ladder(&graph, &long_params), Some(mps_long));

        // Non-ladder samplers leave `beta_ladder` as `None`.
        let sb = SbSampler::new(DSB);
        let greedy = GreedySampler::new();
        let pairworm = PairWormSampler::new();
        let tileworm = TileWormSampler::new();
        let gadget = GadgetRepairSampler::new();
        let flow = FlowSampler::new();
        let routing = RoutingSampler::new();
        let flow_loops = FlowLoopsSampler::new();
        let dipolar = DipolarSampler::new();
        for (name, got) in [
            ("sb", sb.beta_ladder(&graph, &params)),
            ("greedy", greedy.beta_ladder(&graph, &params)),
            ("pairworm", pairworm.beta_ladder(&graph, &params)),
            ("tileworm", tileworm.beta_ladder(&graph, &params)),
            ("gadget-repair", gadget.beta_ladder(&graph, &params)),
            ("flow", flow.beta_ladder(&graph, &params)),
            ("routing", routing.beta_ladder(&graph, &params)),
            ("flow-loops", flow_loops.beta_ladder(&graph, &params)),
            ("dipolar", dipolar.beta_ladder(&graph, &params)),
        ] {
            assert!(got.is_none(), "{name} has no beta ladder");
        }
    }

    #[test]
    fn new_and_sample_returns_num_reads_of_pm1_spins() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        let graph = tiny_ferro();
        let params = tiny_params(4);
        let results = sampler
            .sample(&graph, &params)
            .expect("CpuSampler::sample should not reject");
        assert_eq!(results.len(), params.num_reads);
        for r in &results {
            assert_eq!(r.spins.len(), 2);
            assert!(
                r.spins.iter().all(|&s| s == 1 || s == -1),
                "spins must be ±1, got {:?}",
                r.spins
            );
        }
    }

    /// One kernel under test: graph and params in, spins of each read out.
    type Kernel<'a> = &'a dyn Fn(&IsingGraph, &SampleParams) -> Vec<Vec<i8>>;

    /// A 32-node ring with couplings `±scale`. A scale of one sends SA down
    /// its integer path; a non-integer scale sends it down the f64 path.
    fn hot_ring(scale: f64) -> IsingGraph {
        let n = 32;
        IsingGraph::new(
            vec![0.0; n],
            (0..n)
                .map(|i| if i % 3 == 0 { scale } else { -scale })
                .collect(),
            (0..n).map(|i| (i, (i + 1) % n)).collect(),
        )
    }

    /// A hot, short anneal, where samples are close to uniform and so depend
    /// visibly on the seed.
    fn hot_params(seed: u64) -> SampleParams {
        SampleParams {
            num_reads: 8,
            num_sweeps: 4,
            beta_range: Some((0.01, 0.02)),
            seed,
            ..Default::default()
        }
    }

    /// Reads from the hot anneal on the ring with couplings `±scale`.
    fn hot_reads(sampler: Kernel<'_>, scale: f64, seed: u64) -> Vec<Vec<i8>> {
        sampler(&hot_ring(scale), &hot_params(seed))
    }

    /// `--solve` hands the kernels a full 64-bit seed. Seeds that differ in one
    /// bit must give different samples, and the same seed the same samples,
    /// for every production kernel. The pairs differ in bit 40, in bit 63, and
    /// in bit 0 of a seed above 2^53, which an f64 round trip would merge into
    /// one seed. Each runs on unit and on fractional couplings, so SA's integer
    /// and f64 paths both see the seed.
    #[test]
    fn the_high_half_of_the_seed_reaches_every_production_kernel() {
        let spins = |reads: Vec<SamplerResult>| reads.into_iter().map(|r| r.spins).collect();
        let sa = CpuSampler::new(Algorithm::Sa);
        let gibbs = GibbsCpuSampler(CpuSampler::new(Algorithm::Gibbs));
        let sb = SbSampler::new(DSB);
        let kernels: [(&str, Kernel<'_>); 3] = [
            ("sa", &|g, p| spins(sa.sample(g, p).expect("sa"))),
            ("gibbs", &|g, p| spins(gibbs.sample(g, p).expect("gibbs"))),
            ("sb", &|g, p| spins(sb.sample(g, p).expect("sb"))),
        ];
        let low = 0x0000_0000_dead_beef_u64;
        let top = low | (1 << 63);
        let pairs = [(low, low | (1 << 40)), (low, top), (top, top ^ 1)];
        let scales = [1.0, 0.375];
        let sa_arithmetic = |scale| {
            let (_, arithmetic, _) =
                sample_sa_scalar(&hot_ring(scale), &hot_params(low), None).expect("uncancelled");
            arithmetic
        };
        assert_eq!(sa_arithmetic(scales[0]), ScalarArithmetic::Int);
        assert_eq!(sa_arithmetic(scales[1]), ScalarArithmetic::F64);
        for (name, kernel) in kernels {
            for scale in scales {
                let reads = |seed| hot_reads(kernel, scale, seed);
                assert_eq!(reads(low), reads(low), "{name}, scale {scale}");
                for (a, b) in pairs {
                    assert_ne!(
                        reads(a),
                        reads(b),
                        "{name}, scale {scale}: {a:#x} vs {b:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn stream_width_is_at_least_one() {
        let sampler = CpuSampler::new(Algorithm::Gibbs);
        assert!(sampler.stream_width() >= 1);
    }

    /// The advertised and default live widths must agree, or every default
    /// SA session logs a misdeclaration error (SPEC section 8: the
    /// `--capabilities` answer and the in-session reply are one message).
    #[test]
    fn sa_declared_width_matches_default_live_width() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        assert_eq!(
            CpuSampler::declared_stream_width(),
            u32::try_from(sampler.stream_width()).unwrap_or(u32::MAX)
        );
    }

    /// Same agreement for the Gibbs binary's wrapper type.
    #[test]
    fn gibbs_declared_width_matches_default_live_width() {
        let sampler = GibbsCpuSampler(CpuSampler::new(Algorithm::Gibbs));
        assert_eq!(
            GibbsCpuSampler::declared_stream_width(),
            u32::try_from(sampler.stream_width()).unwrap_or(u32::MAX)
        );
    }

    #[test]
    fn apply_config_num_cpus_sets_stream_width() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        sampler.apply_config("num_cpus = 1");
        assert_eq!(sampler.stream_width(), 1);
    }

    #[test]
    fn apply_config_absent_num_cpus_keeps_default_width() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        let default_width = sampler.stream_width();
        sampler.apply_config("");
        assert_eq!(sampler.stream_width(), default_width);
        sampler.apply_config("num_sweeps = 128");
        assert_eq!(sampler.stream_width(), default_width);
    }

    #[test]
    fn apply_config_oversized_num_cpus_clamps_to_default_width() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        let default_width = sampler.stream_width();
        sampler.apply_config("num_cpus = 1000000");
        assert_eq!(sampler.stream_width(), default_width);
    }

    #[tokio::test]
    async fn sample_stream_one_job_round_trip() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        let (job_tx, job_rx) = tokio::sync::mpsc::channel::<StreamJob>(1);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<StreamResult>(1);

        let job_id = b"job-stream-1".to_vec();
        job_tx
            .send(StreamJob {
                job_id: job_id.clone(),
                graph: tiny_ferro(),
                params: tiny_params(1),
                watermark: None,
            })
            .await
            .expect("send StreamJob");
        // Close input so sample_stream drains workers and returns.
        drop(job_tx);

        let pump = tokio::task::spawn_blocking(move || {
            sampler.sample_stream(job_rx, out_tx, CancelToken::default());
        });

        let got = tokio::time::timeout(Duration::from_secs(30), out_rx.recv())
            .await
            .expect("timeout waiting for StreamResult")
            .expect("output channel closed without a result");

        assert_eq!(got.job_id, job_id);
        let StreamOutcome::Completed(result) = got.outcome else {
            assert_eq!("got", "Completed outcome");
            return;
        };
        let results = result.expect("stream job should succeed");
        assert_eq!(results.len(), 1);
        assert!(results[0].spins.iter().all(|&s| s == 1 || s == -1));

        // Pump finishes after the closed input is fully drained.
        tokio::time::timeout(Duration::from_secs(30), pump)
            .await
            .expect("timeout waiting for sample_stream to exit")
            .expect("spawn_blocking join");

        assert!(
            out_rx.recv().await.is_none(),
            "exactly one StreamResult expected"
        );
    }

    /// An in-flight SA job must abort at a sweep checkpoint instead of
    /// running to completion. The job returns `Cancelled` so the coordinator
    /// credit path stays the same as the dequeue cancel.
    #[tokio::test]
    async fn in_flight_sa_attempt_cancels_at_sweep_checkpoint() {
        let sampler = CpuSampler::new(Algorithm::Sa);
        // Pin to one worker so bounded-channel backpressure proves `job-long`
        // has been popped by worker 0 and entered `sample_ising_cancellable`.
        sampler.apply_config("num_cpus = 1");
        let (job_tx, job_rx) = tokio::sync::mpsc::channel::<StreamJob>(1);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<StreamResult>(4);
        let cancel = CancelToken::default();
        let cancel_for_pump = cancel.clone();

        // A 400-node chain with many sweeps cannot finish in the cancel
        // window. A two-node job can, and that would hide a missing
        // mid-sweep check behind a Completed result.
        let n = 400;
        let h = vec![0.0; n];
        let j = vec![-1.0; n - 1];
        let edges: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
        let graph = IsingGraph::new(h, j, edges);

        job_tx
            .send(StreamJob {
                job_id: b"job-long".to_vec(),
                graph,
                params: SampleParams {
                    num_reads: 1,
                    num_sweeps: 2_000_000,
                    seed: 7,
                    ..Default::default()
                },
                watermark: Some(3),
            })
            .await
            .expect("send job-long");

        let pump = tokio::task::spawn_blocking(move || {
            sampler.sample_stream(job_rx, out_tx, cancel_for_pump);
        });

        let tiny = || StreamJob {
            job_id: Vec::new(),
            graph: tiny_ferro(),
            params: SampleParams {
                num_reads: 1,
                num_sweeps: 1,
                seed: 1,
                ..Default::default()
            },
            watermark: Some(3),
        };
        let mut filler = tiny();
        filler.job_id = b"job-filler".to_vec();
        job_tx.send(filler).await.expect("send job-filler");

        let mut probe = tiny();
        probe.job_id = b"job-probe".to_vec();
        job_tx.send(probe).await.expect("send job-probe");

        // Reserving a slot completes only after the pump has received
        // `job-probe` from `job_rx`, which requires pushing `job-filler` into
        // the width-1 `work_tx` — proving worker 0 has already popped
        // `job-long` and entered the sweep loop.
        let permit = tokio::time::timeout(Duration::from_secs(2), job_tx.reserve())
            .await
            .expect("timeout waiting for worker 0 to start job-long")
            .expect("job channel closed unexpectedly");
        drop(permit);

        cancel.cancel_through(3);
        drop(job_tx);

        let got = tokio::time::timeout(Duration::from_secs(2), out_rx.recv())
            .await
            .expect("in-flight cancel did not abort the job promptly")
            .expect("output channel closed without a result");
        assert_eq!(got.job_id, b"job-long");
        assert!(
            matches!(got.outcome, StreamOutcome::Cancelled),
            "abandoned job must emit Cancelled, got {:?}",
            std::mem::discriminant(&got.outcome)
        );

        tokio::time::timeout(Duration::from_secs(5), pump)
            .await
            .expect("timeout waiting for sample_stream to exit")
            .expect("spawn_blocking join");
    }

    /// A live CancelToken that never fires must not change the RNG stream or
    /// the flip order. Results stay bit-identical to [`sample_ising`].
    #[test]
    fn uncancelled_guard_matches_sample_ising_bit_for_bit() {
        let graph = tiny_ferro();
        let params = SampleParams {
            num_reads: 4,
            num_sweeps: 64,
            seed: 99,
            ..Default::default()
        };
        let baseline = sample_ising(&graph, &params, Algorithm::Sa);
        let guard = CancelToken::default();
        let live = sampler_core::sample_ising_cancellable(
            &graph,
            &params,
            Algorithm::Sa,
            Some((&guard, Some(4))),
        )
        .expect("a live generation must not cancel");
        assert_eq!(baseline.len(), live.len());
        for (a, b) in baseline.iter().zip(live.iter()) {
            assert_eq!(a.spins, b.spins);
            assert_eq!(a.energy_milli, b.energy_milli);
        }
    }
}
