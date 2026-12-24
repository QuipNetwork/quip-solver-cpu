//! Size limits, capability constants, and `backend_toml` core-budget
//! handling shared by every CPU sampler.

use quip_solver_core::adapt::AdaptBounds;
use quip_solver_core::SampleError;
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest model the SA, MSA and research samplers take. Node ids stay below 2^31 (bit 31 of
/// a `sa_int` neighbour id is the coupling sign) and directed edge slots below
/// 2^32 (`u32` CSR offsets). Memory, not index width, bounds a job inside these
/// caps. Sized for the 2M-variable SHA-256 QUBO (QUI-1807).
pub(crate) const DEFAULT_MAX_NODES: u32 = 4_194_304;
pub(crate) const DEFAULT_MAX_EDGES: u32 = 67_108_864;

pub(crate) fn check_sample_size(nodes: usize, edges: usize) -> Result<(), SampleError> {
    crate::sa_msc_f64::check_size(nodes, edges).map_err(|_| SampleError::Capacity)
}

/// Model limits of every kernel that samples the f64 graph: no degree or
/// local-field cap, and every milli coefficient represented exactly. The
/// integer fast paths (`sa_int`, `sa_msc`) take only the models they hold
/// exactly and fall back to the f64 kernel for the rest, so they share these.
///
/// On `quip-cpu-msa` and `quip-cpu-fsa` that makes 1 milli exact, but not
/// always MSA or FSA: a model outside the integer fast path (a coupling outside
/// `{-1, 0, +1}`, or a field that is not a whole number of magnitude at most
/// 100) runs on the plain `cpu-sa` kernel. On `quip-cpu-msa` a field above 1 in magnitude, or a
/// node with more than 63 bonds counting its field, sends the model to the
/// tabulated FSA kernel instead. A solver selector that needs MSA itself has to
/// check the model as well as these limits.
pub(crate) const F64_LIMITS: quip_solver_core::ModelLimits = quip_solver_core::ModelLimits {
    max_degree: Some(0),
    max_local_field_milli: Some(0),
    exact_resolution_milli: Some(1),
};

/// Features of the f64 Metropolis and Gibbs identities. Each builds its ladder
/// with `build_beta_schedule`, which honours `SampleParams::schedule`.
pub(crate) const STREAMING_LINEAR: &[&str] =
    &["streaming", quip_solver_core::LINEAR_SCHEDULE_FEATURE];

/// Features of the single-lane identities whose ladder honours
/// `SampleParams::schedule`: the SA variants and the tensor-network kernels.
pub(crate) const LINEAR_ONLY: &[&str] = &[quip_solver_core::LINEAR_SCHEDULE_FEATURE];

/// CPU adapt envelope.
///
/// Sized so one SA attempt on an Advantage2-scale graph finishes inside a
/// typical cancelled round. The previous bounds came from the Python GPU
/// miner. They asked for about four times the Metal work on a CPU. One
/// read of 3324 sweeps took 571 ms on that topology. 415 reads at that
/// depth is about 4 minutes serial, and longer once 16 workers share the
/// machine. A 6-minute reseed then cancels the attempt before it returns.
pub(crate) const CPU_ADAPT: AdaptBounds = AdaptBounds {
    min_sweeps: 64,
    max_sweeps: 1024,
    min_reads: 64,
    max_reads: 128,
    reads_solution_min_factor: 0,
    reads_solution_max_factor: 0,
    reads_solution_floor_factor: 0,
};

/// Why a `num_cpus` setting cannot be applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumCpusError {
    /// Operator set zero or a negative count.
    NonPositive {
        /// The value from `backend_toml`.
        requested: i64,
    },
    /// The TOML is not a table this backend can read.
    InvalidToml,
}

impl std::fmt::Display for NumCpusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonPositive { requested } => {
                write!(f, "num_cpus must be a positive integer, got {requested}")
            }
            Self::InvalidToml => write!(f, "backend_toml is not valid TOML"),
        }
    }
}

/// CPU `[cpu]` subsection of `Configure.backend_toml`.
#[derive(serde::Deserialize, Default)]
struct CpuBackendConfig {
    num_cpus: Option<i64>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

/// `pub(crate)`: also the base of `declared_stream_width` on both CPU sampler
/// types — [`CpuSampler`](crate::CpuSampler) (SA) advertises it whole,
/// [`GibbsCpuSampler`](crate::GibbsCpuSampler)
/// divides it by the default worker count (see
/// [`Sampler::declared_stream_width`](quip_solver_core::Sampler::declared_stream_width)).
pub(crate) fn host_parallelism() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Default `Sampler::declared_stream_width` for one-model-per-core CPU samplers.
pub(crate) fn default_declared_stream_width() -> u32 {
    u32::try_from(host_parallelism()).unwrap_or(u32::MAX)
}

/// Cap a requested core budget at the host parallelism. Never returns 0.
pub(crate) fn resolve_core_budget(requested: usize, available: usize) -> usize {
    requested.min(available).max(1)
}

/// Read `num_cpus` from `backend_toml`. `None` means the key is absent.
pub(crate) fn parse_num_cpus(backend_toml: &str) -> Result<Option<usize>, NumCpusError> {
    if backend_toml.trim().is_empty() {
        return Ok(None);
    }
    let cfg: CpuBackendConfig =
        toml::from_str(backend_toml).map_err(|_| NumCpusError::InvalidToml)?;
    warn_cpu_unknown_fields(cfg.unknown.keys());
    check_num_cpus(cfg.num_cpus)
}

/// Schedule keys belong to cpu-sa and can accompany shared CPU configuration.
pub(crate) fn warn_cpu_unknown_fields<'a>(keys: impl Iterator<Item = &'a String>) {
    quip_solver_core::config::warn_unknown_fields(
        "cpu",
        keys.filter(|key| !crate::knee_sa::CONFIG_KEYS.contains(&key.as_str())),
    );
}

/// Validate a `num_cpus` value read from `backend_toml`.
pub(crate) fn check_num_cpus(value: Option<i64>) -> Result<Option<usize>, NumCpusError> {
    match value {
        None => Ok(None),
        Some(n) if n <= 0 => Err(NumCpusError::NonPositive { requested: n }),
        Some(n) => Ok(Some(usize::try_from(n).unwrap_or(usize::MAX))),
    }
}

/// Store a validated `num_cpus`, clamped to host parallelism.
pub(crate) fn store_num_cpus(cell: &AtomicUsize, requested: usize) {
    let available = host_parallelism();
    let budget = resolve_core_budget(requested, available);
    if budget < requested {
        tracing::debug!(
            requested,
            available,
            budget,
            "num_cpus exceeds host parallelism; clamped"
        );
    }
    cell.store(budget, Ordering::Release);
}

/// Resolve a stored core budget. 0 means the operator set nothing, so the
/// whole host is the budget.
pub(crate) fn core_budget(cell: &AtomicUsize) -> usize {
    match cell.load(Ordering::Acquire) {
        0 => host_parallelism(),
        n => n,
    }
}

/// Store `num_cpus` from `backend_toml` into `cell`, clamped to the host.
///
/// Shared by every CPU backend. A sampler that skips this silently ignores the
/// operator's core budget and oversubscribes the host, so each `Sampler` impl
/// in this crate must call it from `apply_config`.
pub(crate) fn apply_num_cpus(cell: &AtomicUsize, backend_toml: &str) -> Result<(), NumCpusError> {
    if let Some(requested) = parse_num_cpus(backend_toml)? {
        store_num_cpus(cell, requested);
    }
    Ok(())
}

/// Apply `num_cpus` from `backend_toml` into `cell`, or log and exit 64 on rejection.
pub(crate) fn apply_num_cpus_or_reject(cell: &AtomicUsize, backend_toml: &str) {
    if let Err(e) = apply_num_cpus(cell, backend_toml) {
        tracing::error!(error = %e, "cpu num_cpus rejected");
        reject_config(e);
    }
}

/// Refuse bad configuration at handshake. A typo must not look like it worked.
#[expect(
    clippy::exit,
    clippy::print_stderr,
    reason = "an invalid backend_toml setting is an operator typo; refuse to start \
              rather than silently fall back"
)]
pub(crate) fn reject_config(error: impl std::fmt::Display) -> ! {
    eprintln!("configuration error: {error}");
    std::process::exit(64);
}

/// Parse a family sampler's `backend_toml` and apply its `num_cpus` to `cell`.
///
/// An empty string gives `T::default()`. TOML that does not parse as `T`
/// refuses to start, as does a zero or negative `num_cpus`. Unknown keys are
/// logged as a warning. Returns the parsed settings for the family to read.
pub(crate) fn parse_family_toml<T: DeserializeOwned + Default>(
    backend_toml: &str,
    cell: &AtomicUsize,
    num_cpus: impl Fn(&T) -> Option<i64>,
    unknown: impl Fn(&T) -> &BTreeMap<String, toml::Value>,
) -> T {
    let config: T = if backend_toml.trim().is_empty() {
        T::default()
    } else {
        match toml::from_str(backend_toml) {
            Ok(config) => config,
            Err(_) => reject_config(NumCpusError::InvalidToml),
        }
    };
    warn_cpu_unknown_fields(unknown(&config).keys());
    match check_num_cpus(num_cpus(&config)) {
        Ok(Some(requested)) => store_num_cpus(cell, requested),
        Ok(None) => {}
        Err(e) => {
            tracing::error!(error = %e, "cpu num_cpus rejected");
            reject_config(e);
        }
    }
    config
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_sa_sampler_size_preflight_uses_advertised_caps() {
        assert_eq!(check_sample_size(4_194_304, 67_108_864), Ok(()));
        assert_eq!(check_sample_size(4_194_305, 0), Err(SampleError::Capacity));
        assert_eq!(check_sample_size(1, 67_108_865), Err(SampleError::Capacity));
    }

    #[test]
    fn parse_num_cpus_rejects_zero_and_negative() {
        assert_eq!(
            parse_num_cpus("num_cpus = 0"),
            Err(NumCpusError::NonPositive { requested: 0 })
        );
        assert_eq!(
            parse_num_cpus("num_cpus = -3"),
            Err(NumCpusError::NonPositive { requested: -3 })
        );
    }

    #[test]
    fn parse_num_cpus_absent_is_none() {
        assert_eq!(parse_num_cpus("").unwrap(), None);
        assert_eq!(parse_num_cpus("num_sweeps = 128").unwrap(), None);
    }

    #[test]
    fn resolve_core_budget_clamps_oversized() {
        assert_eq!(resolve_core_budget(32, 8), 8);
        assert_eq!(resolve_core_budget(4, 8), 4);
        assert_eq!(resolve_core_budget(1, 8), 1);
    }

    /// A CPU attempt on the logged Advantage2 problem must finish inside a
    /// cancelled round. One read of 3324 sweeps took 571 ms on that
    /// topology. Sixteen workers slowed a small batch by about 3x. Serial
    /// time must stay under 120 s so a 6-minute reseed still sees a
    /// completed attempt after that contention.
    #[test]
    fn cpu_adapt_attempt_fits_a_cancelled_round() {
        use quip_solver_core::adapt::adapt_params;

        let p = adapt_params(-14_518_191, 1, 4577, 41515, &[0], &CPU_ADAPT);
        let product = u64::from(p.num_reads) * u64::from(p.num_sweeps);
        const MS_PER_SWEEP_READ: f64 = 571.0 / 3324.0;
        let serial_ms = product as f64 * MS_PER_SWEEP_READ;
        assert!(
            serial_ms < 120_000.0,
            "CPU adapt asks for {product} sweep-reads ({serial_ms:.0} ms serial) \
             at the logged problem; that misses a 6-minute cancelled round \
             once 16 workers share the machine"
        );
    }

    mod prop {
        use super::*;
        use proptest::prelude::*;
        use proptest::test_runner::FileFailurePersistence;

        proptest! {
            #![proptest_config(ProptestConfig {
                failure_persistence: Some(Box::new(FileFailurePersistence::Off)),
                ..ProptestConfig::default()
            })]

            #[test]
            fn parse_num_cpus_never_panics_on_arbitrary_input(s in ".*") {
                let _ = parse_num_cpus(&s);
            }

            #[test]
            fn parse_num_cpus_round_trips_positive_integers(n in 1_i64..=10_000_000) {
                let toml = format!("num_cpus = {n}");
                prop_assert_eq!(parse_num_cpus(&toml), Ok(Some(usize::try_from(n).unwrap())));
            }

            #[test]
            fn parse_num_cpus_rejects_all_non_positive_integers(n in -10_000_000_i64..=0) {
                let toml = format!("num_cpus = {n}");
                prop_assert_eq!(
                    parse_num_cpus(&toml),
                    Err(NumCpusError::NonPositive { requested: n })
                );
            }
        }
    }
}
