//! The streaming pump every CPU sampler runs its jobs through.

use quip_solver_core::{
    CancelToken, IsingGraph, SampleError, SampleParams, SamplerResult, StreamJob, StreamOutcome,
    StreamResult,
};

/// Why a stream kernel returned no samples.
///
/// `Cancelled` reports the token observed at a kernel checkpoint; `Reject`
/// carries the per-job [`SampleError`] the session maps to a wire reject —
/// the stream-path analog of what
/// [`Sampler::sample`](quip_solver_core::Sampler::sample) returns, so the two
/// paths cannot classify the same condition differently.
pub(crate) enum StreamKernelError {
    /// The kernel observed the cancel token and aborted the attempt.
    Cancelled,
    /// The backend refuses this job; the session rejects it on the wire.
    Reject(SampleError),
}

impl StreamKernelError {
    pub(crate) fn declined(detail: impl Into<String>) -> Self {
        Self::Reject(SampleError::Declined(detail.into()))
    }

    pub(crate) fn into_sample_error(self) -> SampleError {
        match self {
            Self::Reject(error) => error,
            // Synchronous callers pass no cancel token, so `Cancelled` is unreachable there.
            Self::Cancelled => SampleError::Declined("cancelled".to_owned()),
        }
    }
}

/// Shared streaming pump for every CPU sampler.
///
/// Runs `width` worker threads over an MPMC hand-off: this thread pulls from
/// the async job channel and each worker takes one model at a time. Cancelled
/// generations are dropped here, before a worker ever touches the graph. The
/// kernel also receives the guard so a long in-flight attempt can abort at
/// its own checkpoints.
///
/// The pump waits for the first job before it reads `width`. The session
/// applies `Configure.backend_toml` before any job, so a `num_cpus` setting
/// is visible when the workers start.
///
/// Every CPU sampler type calls this, so the cancellation and
/// panic-propagation semantics cannot drift between binaries.
pub(crate) fn run_stream_pump<K, F>(
    width: F,
    kernel: K,
    jobs: tokio::sync::mpsc::Receiver<StreamJob>,
    out: tokio::sync::mpsc::Sender<StreamResult>,
    cancel: &CancelToken,
) where
    F: FnOnce() -> usize,
    K: Fn(
            &IsingGraph,
            &SampleParams,
            &CancelToken,
            Option<u64>,
        ) -> Result<Vec<SamplerResult>, StreamKernelError>
        + Send
        + Sync
        + Clone
        + 'static,
{
    run_job_pump(
        width,
        move |j: &StreamJob, token: &CancelToken| kernel(&j.graph, &j.params, token, j.watermark),
        jobs,
        out,
        cancel,
    );
}

/// A job the stream pump can hand to a worker: its cancel watermark and its id.
pub(crate) trait PumpJob: Send + 'static {
    fn watermark(&self) -> Option<u64>;
    fn into_job_id(self) -> Vec<u8>;
}

impl PumpJob for StreamJob {
    fn watermark(&self) -> Option<u64> {
        self.watermark
    }

    fn into_job_id(self) -> Vec<u8> {
        self.job_id
    }
}

impl PumpJob for quip_solver_core::WarmStreamJob {
    fn watermark(&self) -> Option<u64> {
        self.job.watermark
    }

    fn into_job_id(self) -> Vec<u8> {
        self.job.job_id
    }
}

/// [`run_stream_pump`] over any [`PumpJob`]: the kernel receives the whole job.
pub(crate) fn run_job_pump<J, K, F>(
    width: F,
    kernel: K,
    mut jobs: tokio::sync::mpsc::Receiver<J>,
    out: tokio::sync::mpsc::Sender<StreamResult>,
    cancel: &CancelToken,
) where
    J: PumpJob,
    F: FnOnce() -> usize,
    K: Fn(&J, &CancelToken) -> Result<Vec<SamplerResult>, StreamKernelError>
        + Send
        + Sync
        + Clone
        + 'static,
{
    let Some(first) = jobs.blocking_recv() else {
        return;
    };
    let width = width().max(1);
    let (work_tx, work_rx) = crossbeam_channel::bounded::<J>(width);
    let workers: Vec<_> = (0..width)
        .map(|_| {
            let work_rx = work_rx.clone();
            let out = out.clone();
            let kernel = kernel.clone();
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                for j in work_rx.iter() {
                    let t0 = std::time::Instant::now();
                    let step = kernel(&j, &cancel);
                    let device_access_time_us = t0.elapsed().as_micros() as u64;
                    let outcome = match step {
                        Err(StreamKernelError::Cancelled) => StreamOutcome::Cancelled,
                        // Post-run check, mirroring the upstream default
                        // `sample_stream`: a cancel raised while the kernel
                        // ran — or against a kernel that never polls the
                        // token — must suppress the completion, or a reseed
                        // can score a stale generation.
                        Ok(samples) => {
                            if cancel.is_cancelled(j.watermark()) {
                                StreamOutcome::Cancelled
                            } else {
                                StreamOutcome::Completed(Ok(samples))
                            }
                        }
                        Err(StreamKernelError::Reject(e)) => {
                            // A cancel also wins over a per-job reject unless
                            // the error is session-fatal (upstream keeps a
                            // `DeviceFault` visible through a cancel).
                            let fatal = e.is_fatal();
                            if cancel.is_cancelled(j.watermark()) && !fatal {
                                StreamOutcome::Cancelled
                            } else {
                                StreamOutcome::Completed(Err(e))
                            }
                        }
                    };
                    if out
                        .blocking_send(StreamResult {
                            job_id: j.into_job_id(),
                            outcome,
                            device_access_time_us,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
        })
        .collect();
    drop(work_rx);

    let mut pending = Some(first);
    loop {
        let j = match pending.take() {
            Some(j) => j,
            None => match jobs.blocking_recv() {
                Some(j) => j,
                None => break,
            },
        };
        // Abandoned generations are dropped here, before a worker ever
        // touches the graph: a reseed can leave the queue full of stale
        // nonces, and sampling one would waste the round for nothing.
        if cancel.is_cancelled(j.watermark()) {
            if out
                .blocking_send(StreamResult {
                    job_id: j.into_job_id(),
                    outcome: StreamOutcome::Cancelled,
                    device_access_time_us: 0,
                })
                .is_err()
            {
                break;
            }
            continue;
        }
        if work_tx.send(j).is_err() {
            break;
        }
    }
    drop(work_tx); // close -> workers drain and exit
    drop(out);
    for w in workers {
        // A panicking worker never emits a StreamResult for its in-flight
        // job, so swallowing the join error would silently shrink the pump
        // width for the rest of the session. The worker's own panic message
        // already reached stderr via the default hook; re-raise here so the
        // failure propagates instead of degrading throughput unnoticed.
        if let Err(payload) = w.join() {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_ising;
    use quip_solver_core::Algorithm;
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

    /// Hypothesis: the shared pump drops an abandoned generation before any
    /// worker touches the graph, and reports it as `Cancelled` with zero device
    /// time. A reseed can leave the queue full of stale nonces, and sampling one
    /// would waste the round.
    #[tokio::test]
    async fn run_stream_pump_cancels_abandoned_generations_before_sampling() {
        let (job_tx, job_rx) = tokio::sync::mpsc::channel::<StreamJob>(1);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<StreamResult>(1);
        let cancel = CancelToken::default();
        cancel.cancel_through(7);

        let job_id = b"job-stale".to_vec();
        job_tx
            .send(StreamJob {
                job_id: job_id.clone(),
                graph: tiny_ferro(),
                params: tiny_params(1),
                watermark: Some(7),
            })
            .await
            .expect("send StreamJob");
        drop(job_tx);

        let pump = tokio::task::spawn_blocking(move || {
            run_stream_pump(
                || 2,
                |g, p, _, _| Ok(sample_ising(g, p, Algorithm::Sa)),
                job_rx,
                out_tx,
                &cancel,
            );
        });

        let got = tokio::time::timeout(Duration::from_secs(30), out_rx.recv())
            .await
            .expect("timeout waiting for StreamResult")
            .expect("output channel closed without a result");
        assert_eq!(got.job_id, job_id);
        assert!(
            matches!(got.outcome, StreamOutcome::Cancelled),
            "a cancelled generation must not be sampled"
        );
        assert_eq!(got.device_access_time_us, 0);

        tokio::time::timeout(Duration::from_secs(30), pump)
            .await
            .expect("timeout waiting for run_stream_pump to exit")
            .expect("spawn_blocking join");
    }

    /// Hypothesis: a per-job refusal from the kernel reaches the wire as a
    /// reject, not an empty completion the coordinator would count as a
    /// served job.
    #[tokio::test]
    async fn kernel_reject_passes_through_the_pump_as_an_error() {
        let (job_tx, job_rx) = tokio::sync::mpsc::channel::<StreamJob>(1);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<StreamResult>(1);
        job_tx
            .send(StreamJob {
                job_id: b"job-too-big".to_vec(),
                graph: tiny_ferro(),
                params: tiny_params(1),
                watermark: None,
            })
            .await
            .expect("send StreamJob");
        drop(job_tx);

        let pump = tokio::task::spawn_blocking(move || {
            run_stream_pump(
                || 1,
                |_, _, _, _| Err(StreamKernelError::Reject(SampleError::Capacity)),
                job_rx,
                out_tx,
                &CancelToken::default(),
            );
        });

        let got = tokio::time::timeout(Duration::from_secs(30), out_rx.recv())
            .await
            .expect("timeout waiting for StreamResult")
            .expect("output channel closed without a result");
        assert!(
            matches!(
                got.outcome,
                StreamOutcome::Completed(Err(SampleError::Capacity))
            ),
            "a kernel reject must pass through as a per-job error"
        );

        tokio::time::timeout(Duration::from_secs(30), pump)
            .await
            .expect("timeout waiting for run_stream_pump to exit")
            .expect("spawn_blocking join");
    }

    /// Hypothesis: a cancel that lands while the kernel is running — or
    /// against a kernel that never polls the token — suppresses the
    /// completion, mirroring the upstream default `sample_stream`. Otherwise
    /// a reseed can score a stale generation.
    #[tokio::test]
    async fn cancel_during_kernel_run_suppresses_the_result() {
        let (job_tx, job_rx) = tokio::sync::mpsc::channel::<StreamJob>(1);
        let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<StreamResult>(1);
        job_tx
            .send(StreamJob {
                job_id: b"job-race".to_vec(),
                graph: tiny_ferro(),
                params: tiny_params(1),
                watermark: Some(5),
            })
            .await
            .expect("send StreamJob");
        drop(job_tx);

        let pump = tokio::task::spawn_blocking(move || {
            run_stream_pump(
                || 1,
                |g, p, token, _| {
                    // The cancel lands mid-run: raise it from inside the
                    // kernel, then complete normally.
                    token.cancel_through(5);
                    Ok(sample_ising(g, p, Algorithm::Sa))
                },
                job_rx,
                out_tx,
                &CancelToken::default(),
            );
        });

        let got = tokio::time::timeout(Duration::from_secs(30), out_rx.recv())
            .await
            .expect("timeout waiting for StreamResult")
            .expect("output channel closed without a result");
        assert!(
            matches!(got.outcome, StreamOutcome::Cancelled),
            "a cancel raised during the run must suppress the completion"
        );

        tokio::time::timeout(Duration::from_secs(30), pump)
            .await
            .expect("timeout waiting for run_stream_pump to exit")
            .expect("spawn_blocking join");
    }
}
