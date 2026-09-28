use std::time::Duration;

/// Fleet multiplexer knobs. Defaults match a single-robot warmup on a LAN.
#[derive(Clone, Debug)]
pub struct Config {
    /// Wait this long after the first observation in a tick to form a batch.
    pub batch_window: Duration,
    /// Last-mile reserved on every deadline so wait, infer, and delivery cannot eat the hop. Zero on LAN.
    pub radio_budget: Duration,
    /// Maximum distinct robots inferred together. Extra waiters stay queued, earliest need first.
    pub max_batch: usize,
    /// New robots are refused while recent chunk p99 exceeds this.
    pub admit_p99: Duration,
    /// Samples required before p99 is trusted for admission.
    pub min_samples: usize,
    /// Robots admitted before the p99 gate applies. Default 1.
    pub warmup_robots: usize,
    /// Distinct robots allowed to wait behind an in-flight batch. One observation per robot; a newer sequence replaces the waiting one. Overflow fails closed.
    pub queue_depth: usize,
    /// Cap on sidecar / policy time for a batch (also clamped to the earliest deadline minus radio budget).
    pub policy_timeout: Duration,
    /// Cameras allowed on one observation. Extra frames are rejected.
    pub max_cameras: usize,
    /// Decoded JPEG bytes allowed per camera frame.
    pub max_jpeg_bytes: usize,
    /// Drop a robot_id that has not observed in this long. Zero never forgets.
    pub robot_idle: Duration,
    /// Drop a beat whose captured_at is older than this. Zero never ages out.
    pub max_age: Duration,
    /// Drop a beat whose deadline_at is farther than this. Zero never caps the horizon.
    pub max_horizon: Duration,
    /// Joints allowed on one observation or action step. Extra values are rejected.
    pub max_joints: usize,
    /// Action steps allowed on one returned chunk. Extra steps are stripped.
    pub max_steps: usize,
    /// Next sequence may advance by at most this. Zero never caps the jump.
    pub max_sequence_jump: u64,
    /// Bytes allowed in a robot_id. Empty or over-long ids are rejected.
    pub max_robot_id_bytes: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            batch_window: Duration::from_millis(8),
            radio_budget: Duration::ZERO,
            max_batch: 8,
            admit_p99: Duration::from_millis(25),
            min_samples: 16,
            warmup_robots: 1,
            queue_depth: 256,
            policy_timeout: Duration::from_millis(40),
            max_cameras: 8,
            max_jpeg_bytes: 512 * 1024,
            robot_idle: Duration::from_secs(30),
            max_age: Duration::from_millis(100),
            max_horizon: Duration::from_millis(250),
            max_joints: 32,
            max_steps: 16,
            max_sequence_jump: 8,
            max_robot_id_bytes: 64,
        }
    }
}

impl Config {
    pub fn max_batch(&self) -> usize {
        self.max_batch.max(1)
    }

    pub fn warmup_robots(&self) -> usize {
        self.warmup_robots.max(1)
    }

    pub fn queue_depth(&self) -> usize {
        self.queue_depth.max(1)
    }

    pub fn max_joints(&self) -> usize {
        self.max_joints.max(1)
    }

    pub fn max_steps(&self) -> usize {
        self.max_steps.max(1)
    }

    pub fn max_robot_id_bytes(&self) -> usize {
        self.max_robot_id_bytes.max(1)
    }
}
