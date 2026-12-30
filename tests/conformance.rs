//! Protocol conformance: spawn SA and Gibbs miners against quip-solver-conformance.

use quip_proto::v1::RejectReason;
use quip_solver_conformance::driver::{
    drive_miner, drive_miner_bad_configure, drive_miner_bad_welcome, DriverReport,
};
use quip_solver_conformance::solve::{drive_solve, CaseOutcome};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use tokio::sync::Mutex;

/// Serializes this file's tests. Each spawns a real miner process, and
/// `cargo test` runs `#[tokio::test]` cases concurrently on separate threads
/// by default; a miner process (e.g. `quip-cpu-gibbs`) also allocates its own
/// worker threads on top of that, so unbounded parallelism can starve one
/// past the mock coordinator's job deadline and drop a result. These are
/// process-spawning integration tests, so serializing them costs little
/// wall-clock time and buys back determinism. See qrel-p02. The guard is held
/// across the drive await, so the mutex must be the async-aware one.
static GATE: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Drives a miner process while holding [`GATE`], so at most one test in
/// this file spawns a miner at a time.
async fn drive_miner_bounded(bin_path: &str, socket: &str) -> DriverReport {
    let _guard = GATE.lock().await;
    drive_miner(bin_path, socket).await
}

/// Grade the binary built by Cargo against the one-shot solve contract, then
/// check which linear-schedule behaviour it claims. The gate grades the case
/// Passed both when a listing binary solves and when a non-listing one
/// refuses, so this reads the advertised features and runs a linear request
/// itself: solved with a `linear` sampler echo when the binary lists
/// `linear-schedule`, exit 64 with nothing on stdout when it does not.
async fn assert_solve_conformance(bin: &str) {
    let _guard = GATE.lock().await;
    let path = profile_bin(bin);
    let report = drive_solve(&path).await;
    assert!(
        report.is_conformant(),
        "{bin} --solve failed conformance:\n{}",
        report.summary()
    );
    assert_eq!(
        report.outcome("linear-schedule"),
        Some(&CaseOutcome::Passed),
        "{bin}:\n{}",
        report.summary()
    );
    assert_eq!(
        report.outcome("reversed-beta-range"),
        Some(&CaseOutcome::Passed),
        "{bin}:\n{}",
        report.summary()
    );

    let caps = Command::new(&path).arg("--capabilities").output().unwrap();
    let caps: serde_json::Value = serde_json::from_slice(&caps.stdout).unwrap();
    let lists_linear = caps["features"]
        .as_array()
        .is_some_and(|f| f.iter().any(|f| f == "linear-schedule"));
    let problem = serde_json::json!({
        "h": [0.0, 0.0, 0.0, 0.0],
        "j": [-1.0, -1.0, -1.0, -1.0],
        "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
        "num_reads": 2,
        "num_sweeps": 16,
        "sweeps_per_beta": 1,
        "beta_range": null,
        "beta_schedule_type": "linear",
        "seed": 1,
    });
    let mut child = Command::new(&path)
        .arg("--solve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(problem.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if lists_linear {
        assert_eq!(out.status.code(), Some(0), "{bin}: {stderr}");
        let reads: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let reads = reads.as_array().expect("an array of reads");
        assert_eq!(reads.len(), 2, "{bin}");
        for read in reads {
            assert_eq!(read["sampler"]["beta_schedule_type"], "linear", "{bin}");
            assert_eq!(
                read["sampler"]["beta_ladder"]["reported_by"], "sampler",
                "{bin}"
            );
            assert_eq!(read["sampler"]["beta_ladder"]["kind"], "linear", "{bin}");
        }
    } else {
        assert_eq!(out.status.code(), Some(64), "{bin}: {stderr}");
        assert!(out.stdout.is_empty(), "{bin} wrote solutions");
    }
}

#[tokio::test]
async fn quip_cpu_sa_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-sa").await;
}

#[tokio::test]
async fn quip_cpu_gibbs_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-gibbs").await;
}

#[tokio::test]
async fn quip_cpu_sb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-sb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_bsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-bsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_hdsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-hdsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_hbsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-hbsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_gbsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-gbsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_gdsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-gdsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_tedsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-tedsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_sbqa_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-sbqa").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_ggdsb_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-ggdsb").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_fsa_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-fsa").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_msa_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-msa").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_mps_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-mps").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_mfa_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-mfa").await;
}

#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_flatiron_passes_solve_conformance() {
    assert_solve_conformance("quip-cpu-flatiron").await;
}

/// The production binaries advertise their identity's feature and limits:
/// SA and Gibbs anneal a beta ladder and list `linear-schedule`, SB has no
/// ladder and does not. `every_identity_states_its_schedule_feature_and_limits`
/// in `src/lib.rs` checks the same for every identity.
#[test]
fn capabilities_advertise_the_schedule_feature_and_limits() {
    let bins = ["quip-cpu-sa", "quip-cpu-gibbs", "quip-cpu-sb"];
    for bin in bins {
        let out = Command::new(profile_bin(bin))
            .arg("--capabilities")
            .output()
            .unwrap();
        let caps: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let linear = caps["features"]
            .as_array()
            .is_some_and(|f| f.iter().any(|f| f == "linear-schedule"));
        assert_eq!(linear, bin != "quip-cpu-sb", "{bin}: {caps}");
        assert_eq!(caps["maxDegree"], 0, "{bin}: {caps}");
        assert_eq!(caps["maxLocalFieldMilli"], 0, "{bin}: {caps}");
        let resolution = if bin == "quip-cpu-sb" {
            serde_json::Value::Null
        } else {
            serde_json::json!(1)
        };
        assert_eq!(caps["exactResolutionMilli"], resolution, "{bin}: {caps}");
    }
}

/// A socket path unique to this process, binary, and script.
fn socket(bin: &str, script: &str) -> String {
    format!(
        "unix:///tmp/{bin}-{script}-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

/// Drive the full session script, then the two protocol 3 refusal scripts:
/// a version 2 `Welcome` and a `Configure` with a reversed beta range must
/// each end in `Fatal` and exit 64, and the bad `Configure` must send no
/// `Ready`.
async fn assert_session_conformant(bin: &str) {
    let miner = profile_bin(bin);
    let report = drive_miner_bounded(&miner, &socket(bin, "conf")).await;
    assert!(
        report.is_conformant(),
        "{bin} session not conformant:\n{}",
        report.summary()
    );
    assert!(
        report.speaks_beta_ladder(),
        "{bin}: Hello does not advertise protocol 3"
    );
    assert!(
        report.ladder_conformant(),
        "{bin}: beta ladder not conformant: results {:?}, rejects {:?}",
        report.result_job_ids(),
        report.rejects
    );
    for id in [
        &b"job-1"[..],
        b"job-2",
        b"job-hash",
        b"job-sparse",
        b"job-seeded",
        b"job-ladder-default",
        b"job-ladder",
    ] {
        assert!(
            report.result_job_ids().iter().any(|got| got == id),
            "{bin}: missing result for {}: {:?}",
            String::from_utf8_lossy(id),
            report.result_job_ids()
        );
    }
    assert!(
        report.has_reject(b"job-bad-h", RejectReason::Malformed),
        "{bin}: missing MALFORMED reject for job-bad-h: {:?}",
        report.rejects
    );
    assert!(
        report.has_reject(b"job-gate", RejectReason::UnsupportedKind),
        "{bin}: missing UNSUPPORTED_KIND reject for job-gate: {:?}",
        report.rejects
    );
    assert!(
        report.has_reject(b"job-old", RejectReason::Expired),
        "{bin}: missing EXPIRED reject for job-old: {:?}",
        report.rejects
    );
    assert_eq!(report.exit_code, 0, "{bin}: clean shutdown expected");

    let _guard = GATE.lock().await;
    let welcome = drive_miner_bad_welcome(&miner, &socket(bin, "welcome")).await;
    assert!(
        welcome.bad_welcome_conformant(),
        "{bin}: a version 2 Welcome must end in Fatal and exit 64:\n{}",
        welcome.summary()
    );
    let configure = drive_miner_bad_configure(&miner, &socket(bin, "configure")).await;
    assert!(
        configure.bad_configure_conformant(),
        "{bin}: a reversed Configure range must end in Fatal and exit 64:\n{}",
        configure.summary()
    );
}

/// Cross-package binary path (deps/ → profile/ → bin). Cargo builds every
/// binary target of the package before it runs an integration test, in the
/// same profile and with the same features as the test.
fn profile_bin(name: &str) -> String {
    let name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let mut p = std::env::current_exe().expect("test exe path");
    p.pop(); // deps/
    p.pop(); // <profile>/
    p.push(&name);
    p.to_string_lossy().into_owned()
}

#[tokio::test]
async fn quip_cpu_sa_passes_conformance() {
    assert_session_conformant("quip-cpu-sa").await;
}

#[tokio::test]
async fn quip_cpu_gibbs_passes_conformance() {
    assert_session_conformant("quip-cpu-gibbs").await;
}

#[tokio::test]
async fn quip_cpu_sb_passes_conformance() {
    assert_session_conformant("quip-cpu-sb").await;
}

#[test]
fn capabilities_and_version_and_check() {
    for (bin, algo) in [
        ("quip-cpu-sa", "sa"),
        ("quip-cpu-gibbs", "gibbs"),
        ("quip-cpu-sb", "sb"),
    ] {
        let path = profile_bin(bin);

        let out = Command::new(&path).arg("--capabilities").output().unwrap();
        assert!(out.status.success(), "{bin} --capabilities failed");
        let s = String::from_utf8(out.stdout).unwrap();
        assert!(s.contains("\"backend\":\"cpu\""), "{bin}: {s}");
        assert!(
            s.contains(&format!("\"algorithm\":\"{algo}\"")),
            "{bin}: {s}"
        );
        assert!(s.contains("\"protocolVersion\":3"), "{bin}: {s}");

        let out = Command::new(&path).arg("--version").output().unwrap();
        assert!(out.status.success());
        let version = String::from_utf8(out.stdout).unwrap();
        assert!(
            version.trim_end().ends_with("protocol 3"),
            "{bin}: --version must end with protocol 3: {version}"
        );

        assert!(Command::new(&path)
            .arg("--check")
            .status()
            .unwrap()
            .success());
    }
}

/// Ballistic SB drives the same protocol surface as the production binaries.
/// Gated so a default `cargo test` neither builds nor exercises the
/// experimental track.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_bsb_passes_conformance() {
    assert_session_conformant("quip-cpu-bsb").await;
}

/// Every experimental binary and the algorithm string it must report. The
/// capabilities test below drives every row, so adding a binary is one line. This stays scoped to the
/// SB-kernel variants; mfa and mps get their own coverage.
///
/// A slice rather than an array so the loop below reads the same at one row as
/// at four.
#[cfg(feature = "experimental")]
const EXPERIMENTAL_BINS: &[(&str, &str)] = &[
    ("quip-cpu-bsb", "bsb"),
    ("quip-cpu-hdsb", "hdsb"),
    ("quip-cpu-hbsb", "hbsb"),
    ("quip-cpu-gbsb", "gbsb"),
    ("quip-cpu-gdsb", "gdsb"),
    ("quip-cpu-tedsb", "tedsb"),
    ("quip-cpu-sbqa", "sbqa"),
    ("quip-cpu-ggdsb", "ggdsb"),
    ("quip-cpu-fsa", "fsa"),
    ("quip-cpu-msa", "msa"),
    ("quip-cpu-mps", "mps"),
    ("quip-cpu-mfa", "mfa"),
    ("quip-cpu-flatiron", "flatiron"),
];

/// The capabilities, version, and self-check surface of the experimental
/// binaries.
#[cfg(feature = "experimental")]
#[test]
fn experimental_capabilities_and_version_and_check() {
    for &(bin, algo) in EXPERIMENTAL_BINS {
        let path = profile_bin(bin);

        let out = Command::new(&path).arg("--capabilities").output().unwrap();
        assert!(out.status.success(), "{bin} --capabilities failed");
        let s = String::from_utf8(out.stdout).unwrap();
        assert!(s.contains("\"backend\":\"cpu\""), "{bin}: {s}");
        assert!(
            s.contains(&format!("\"algorithm\":\"{algo}\"")),
            "{bin}: {s}"
        );
        assert!(s.contains("\"protocolVersion\":3"), "{bin}: {s}");

        let out = Command::new(&path).arg("--version").output().unwrap();
        assert!(out.status.success());
        let version = String::from_utf8(out.stdout).unwrap();
        assert!(
            version.trim_end().ends_with("protocol 3"),
            "{bin}: --version must end with protocol 3: {version}"
        );

        assert!(Command::new(&path)
            .arg("--check")
            .status()
            .unwrap()
            .success());
    }
}

/// Heated discrete SB drives the same protocol surface as the production
/// binaries. The heating term draws no random numbers, so this is as
/// deterministic as the unheated variants.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_hdsb_passes_conformance() {
    assert_session_conformant("quip-cpu-hdsb").await;
}

/// Heated ballistic SB drives the same protocol surface as the production
/// binaries. This is the strongest heating of the four SB variants, so it is
/// the variant most able to run away numerically; the wall invariant is
/// guarded in the kernel's own tests.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_hbsb_passes_conformance() {
    assert_session_conformant("quip-cpu-hbsb").await;
}

/// The tensor-network miner drives the same protocol surface. On the mock
/// coordinator's small graphs the bond dimension is well above 1, so this
/// exercises the real zip-up rather than only the product-state path.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_mps_passes_conformance() {
    assert_session_conformant("quip-cpu-mps").await;
}

/// The BP-TNS miner drives the same protocol surface. On the mock
/// coordinator's small graphs `select_chi` resolves above 1, so this
/// exercises the gauged gate, the BP pass, and conditioned sampling rather
/// than only the mean-field path.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_flatiron_passes_conformance() {
    assert_session_conformant("quip-cpu-flatiron").await;
}

/// Mean-field annealing drives the same protocol surface. It is the same
/// kernel as `quip-cpu-mps` pinned to bond dimension 1, so this covers the
/// product-state path end to end through the coordinator.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_mfa_passes_conformance() {
    assert_session_conformant("quip-cpu-mfa").await;
}

/// Tabulated-threshold SA drives the same protocol surface.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_fsa_passes_conformance() {
    assert_session_conformant("quip-cpu-fsa").await;
}

/// Multi-spin coded SA drives the same protocol surface.
#[cfg(feature = "experimental")]
#[tokio::test]
async fn quip_cpu_msa_passes_conformance() {
    assert_session_conformant("quip-cpu-msa").await;
}
