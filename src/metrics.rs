use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const WINDOW: usize = 2048;

/// Serve-path counters. Never stores observations, joints, or images.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    inner: Arc<Mutex<Inner>>,
}

#[derive(Debug, Default)]
struct Inner {
    latencies_us: VecDeque<u64>,
    served: u64,
    late_drops: u64,
    backpressure: u64,
    rewound: u64,
    admit_denied: u64,
    superseded: u64,
    batches: u64,
    last_batch_size: u64,
    consecutive_failures: u32,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_serve(&self, latency: Duration) {
        let mut inner = self.inner.lock().expect("metrics lock");
        if inner.latencies_us.len() == WINDOW {
            inner.latencies_us.pop_front();
        }
        inner.latencies_us.push_back(latency.as_micros() as u64);
        inner.served += 1;
        inner.consecutive_failures = 0;
    }

    pub fn record_drop(&self) {
        self.inner.lock().expect("metrics lock").late_drops += 1;
    }

    pub fn record_backpressure(&self) {
        self.inner.lock().expect("metrics lock").backpressure += 1;
    }

    pub fn record_rewind(&self) {
        self.inner.lock().expect("metrics lock").rewound += 1;
    }

    pub fn record_admit_denied(&self) {
        self.inner.lock().expect("metrics lock").admit_denied += 1;
    }

    pub fn record_superseded(&self) {
        self.inner.lock().expect("metrics lock").superseded += 1;
    }

    pub fn record_batch(&self, size: usize) {
        let mut inner = self.inner.lock().expect("metrics lock");
        inner.batches += 1;
        inner.last_batch_size = size as u64;
    }

    pub fn record_failure(&self) {
        let mut inner = self.inner.lock().expect("metrics lock");
        inner.consecutive_failures = inner.consecutive_failures.saturating_add(1);
    }

    pub fn sample_count(&self) -> usize {
        self.inner.lock().expect("metrics lock").latencies_us.len()
    }

    pub fn p99(&self) -> Option<Duration> {
        self.quantile(0.99)
    }

    pub fn snapshot(&self) -> Snapshot {
        let inner = self.inner.lock().expect("metrics lock");
        Snapshot {
            served: inner.served,
            late_drops: inner.late_drops,
            backpressure: inner.backpressure,
            rewound: inner.rewound,
            admit_denied: inner.admit_denied,
            superseded: inner.superseded,
            batches: inner.batches,
            last_batch_size: inner.last_batch_size,
            consecutive_failures: inner.consecutive_failures,
            sample_count: inner.latencies_us.len() as u64,
            p50_us: quantile(&inner.latencies_us, 0.50),
            p99_us: quantile(&inner.latencies_us, 0.99),
        }
    }

    pub fn prometheus(&self, admitted_robots: usize) -> String {
        let snap = self.snapshot();
        let p50 = snap
            .p50_us
            .map(|v| v.to_string())
            .unwrap_or_else(|| "NaN".into());
        let p99 = snap
            .p99_us
            .map(|v| v.to_string())
            .unwrap_or_else(|| "NaN".into());
        format!(
            "\
# HELP robot_inference_act_latency_microseconds Time from enqueue to action chunk.
# TYPE robot_inference_act_latency_microseconds summary
robot_inference_act_latency_microseconds{{quantile=\"0.5\"}} {p50}
robot_inference_act_latency_microseconds{{quantile=\"0.99\"}} {p99}
robot_inference_act_latency_microseconds_count {count}
# HELP robot_inference_served_total On-time action chunks returned.
# TYPE robot_inference_served_total counter
robot_inference_served_total {served}
# HELP robot_inference_late_drops_total Observations dropped after the deadline.
# TYPE robot_inference_late_drops_total counter
robot_inference_late_drops_total {drops}
# HELP robot_inference_backpressure_total Observations refused because the GPU queue was full.
# TYPE robot_inference_backpressure_total counter
robot_inference_backpressure_total {backpressure}
# HELP robot_inference_rewound_total Observations dropped because sequence did not increase or jumped too far.
# TYPE robot_inference_rewound_total counter
robot_inference_rewound_total {rewound}
# HELP robot_inference_admit_denied_total New robots refused while chunk p99 is over budget.
# TYPE robot_inference_admit_denied_total counter
robot_inference_admit_denied_total {denied}
# HELP robot_inference_superseded_total Observations replaced by a newer sequence in the same tick.
# TYPE robot_inference_superseded_total counter
robot_inference_superseded_total {superseded}
# HELP robot_inference_batches_total Policy batches run.
# TYPE robot_inference_batches_total counter
robot_inference_batches_total {batches}
# HELP robot_inference_last_batch_size Robots in the most recent policy batch.
# TYPE robot_inference_last_batch_size gauge
robot_inference_last_batch_size {batch_size}
# HELP robot_inference_consecutive_failures Policy batches that returned no chunk.
# TYPE robot_inference_consecutive_failures gauge
robot_inference_consecutive_failures {failures}
# HELP robot_inference_admitted_robots Robots currently allowed onto this GPU.
# TYPE robot_inference_admitted_robots gauge
robot_inference_admitted_robots {admitted}
",
            count = snap.sample_count,
            served = snap.served,
            drops = snap.late_drops,
            backpressure = snap.backpressure,
            rewound = snap.rewound,
            denied = snap.admit_denied,
            superseded = snap.superseded,
            batches = snap.batches,
            batch_size = snap.last_batch_size,
            failures = snap.consecutive_failures,
            admitted = admitted_robots,
        )
    }

    fn quantile(&self, q: f64) -> Option<Duration> {
        let inner = self.inner.lock().expect("metrics lock");
        quantile(&inner.latencies_us, q).map(Duration::from_micros)
    }
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub served: u64,
    pub late_drops: u64,
    pub backpressure: u64,
    pub rewound: u64,
    pub admit_denied: u64,
    pub superseded: u64,
    pub batches: u64,
    pub last_batch_size: u64,
    pub consecutive_failures: u32,
    pub sample_count: u64,
    pub p50_us: Option<u64>,
    pub p99_us: Option<u64>,
}

fn quantile(samples: &VecDeque<u64>, q: f64) -> Option<u64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted: Vec<u64> = samples.iter().copied().collect();
    sorted.sort_unstable();
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    Some(sorted[idx.min(sorted.len() - 1)])
}

#[cfg(test)]
mod tests {
    use super::Metrics;
    use std::time::Duration;

    #[test]
    fn p99_tracks_slow_serves() {
        let metrics = Metrics::new();
        for _ in 0..99 {
            metrics.record_serve(Duration::from_millis(1));
        }
        metrics.record_serve(Duration::from_millis(40));
        let snap = metrics.snapshot();
        let p99 = metrics.p99().expect("p99");
        assert!(p99 >= Duration::from_millis(1));
        assert!(snap.p50_us.unwrap() <= 2_000);
    }

    #[test]
    fn prometheus_omits_observation_bodies() {
        let metrics = Metrics::new();
        metrics.record_serve(Duration::from_micros(12));
        let text = metrics.prometheus(1);
        assert!(text.contains("quantile=\"0.99\""));
        assert!(text.contains("robot_inference_backpressure_total 0"));
        assert!(text.contains("robot_inference_rewound_total 0"));
        assert!(text.contains("robot_inference_admit_denied_total 0"));
        assert!(!text.contains("jpeg"));
        assert!(!text.contains("joint"));
        assert!(!text.contains("arm-"));
    }

    #[test]
    fn consecutive_failures_reset_on_serve() {
        let metrics = Metrics::new();
        metrics.record_failure();
        metrics.record_failure();
        assert_eq!(metrics.snapshot().consecutive_failures, 2);
        metrics.record_serve(Duration::from_micros(1));
        assert_eq!(metrics.snapshot().consecutive_failures, 0);
    }
}
