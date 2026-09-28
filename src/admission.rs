use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::config::Config;
use crate::metrics::Metrics;

/// First `warmup_robots` are admitted freely. After that, a new robot_id is
/// refused until chunk p99 is at or under the configured budget. A robot that
/// goes silent for `robot_idle` is forgotten so its slot can be reused.
/// Sequences on an admitted robot must strictly increase; a rewind or a jump
/// larger than `max_sequence_jump` is not a new GPU slot, it is System 1.
#[derive(Clone, Debug)]
pub struct Admission {
    inner: Arc<Mutex<Inner>>,
    metrics: Metrics,
    config: Config,
}

#[derive(Debug, Default)]
struct Inner {
    robots: HashMap<String, Slot>,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    last_seen: Instant,
    last_sequence: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Admit,
    Deny,
}

fn forget_idle(robots: &mut HashMap<String, Slot>, idle: std::time::Duration, now: Instant) {
    if idle.is_zero() {
        return;
    }
    robots.retain(|_, slot| now.saturating_duration_since(slot.last_seen) < idle);
}

fn jumped_too_far(prev: u64, sequence: u64, max_jump: u64) -> bool {
    if max_jump == 0 {
        return false;
    }
    sequence - prev > max_jump
}

fn admit(robots: &mut HashMap<String, Slot>, robot_id: &str, now: Instant) {
    robots
        .entry(robot_id.to_string())
        .and_modify(|slot| slot.last_seen = now)
        .or_insert(Slot {
            last_seen: now,
            last_sequence: None,
        });
}

impl Admission {
    pub fn new(config: Config, metrics: Metrics) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner::default())),
            metrics,
            config,
        }
    }

    pub fn check(&self, robot_id: &str) -> Decision {
        self.check_at(robot_id, Instant::now())
    }

    pub fn check_at(&self, robot_id: &str, now: Instant) -> Decision {
        let mut inner = self.inner.lock().expect("admission lock");
        forget_idle(&mut inner.robots, self.config.robot_idle, now);
        if inner.robots.contains_key(robot_id) {
            admit(&mut inner.robots, robot_id, now);
            return Decision::Admit;
        }
        if inner.robots.len() < self.config.warmup_robots() {
            admit(&mut inner.robots, robot_id, now);
            return Decision::Admit;
        }
        if self.metrics.sample_count() < self.config.min_samples {
            return Decision::Deny;
        }
        match self.metrics.p99() {
            Some(p99) if p99 <= self.config.admit_p99 => {
                admit(&mut inner.robots, robot_id, now);
                Decision::Admit
            }
            _ => Decision::Deny,
        }
    }

    /// Record an advancing sequence. False means replay / rewind / jump — System 1.
    pub fn accept_sequence(&self, robot_id: &str, sequence: u64) -> bool {
        self.accept_sequence_at(robot_id, sequence, Instant::now())
    }

    pub fn accept_sequence_at(&self, robot_id: &str, sequence: u64, now: Instant) -> bool {
        let mut inner = self.inner.lock().expect("admission lock");
        forget_idle(&mut inner.robots, self.config.robot_idle, now);
        let Some(slot) = inner.robots.get_mut(robot_id) else {
            return false;
        };
        slot.last_seen = now;
        match slot.last_sequence {
            Some(prev) if sequence <= prev => false,
            Some(prev) if jumped_too_far(prev, sequence, self.config.max_sequence_jump) => false,
            _ => {
                slot.last_sequence = Some(sequence);
                true
            }
        }
    }

    pub fn admitted(&self) -> usize {
        self.admitted_at(Instant::now())
    }

    pub fn admitted_at(&self, now: Instant) -> usize {
        let mut inner = self.inner.lock().expect("admission lock");
        forget_idle(&mut inner.robots, self.config.robot_idle, now);
        inner.robots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission, Decision};
    use crate::config::Config;
    use crate::metrics::Metrics;
    use std::time::{Duration, Instant};

    fn config() -> Config {
        Config {
            warmup_robots: 1,
            min_samples: 1,
            admit_p99: Duration::from_millis(10),
            robot_idle: Duration::ZERO,
            ..Config::default()
        }
    }

    #[test]
    fn first_robot_is_warmup() {
        let admission = Admission::new(config(), Metrics::new());
        assert_eq!(admission.check("arm-01"), Decision::Admit);
        assert_eq!(admission.check("arm-02"), Decision::Deny);
        assert_eq!(admission.admitted(), 1);
    }

    #[test]
    fn second_robot_after_p99_holds() {
        let metrics = Metrics::new();
        metrics.record_serve(Duration::from_millis(4));
        let admission = Admission::new(config(), metrics);
        assert_eq!(admission.check("arm-01"), Decision::Admit);
        assert_eq!(admission.check("arm-02"), Decision::Admit);
        assert_eq!(admission.check("arm-02"), Decision::Admit);
        assert_eq!(admission.admitted(), 2);
    }

    #[test]
    fn second_robot_denied_when_p99_is_over_budget() {
        let metrics = Metrics::new();
        metrics.record_serve(Duration::from_millis(40));
        let admission = Admission::new(config(), metrics);
        assert_eq!(admission.check("arm-01"), Decision::Admit);
        assert_eq!(admission.check("arm-02"), Decision::Deny);
    }

    #[test]
    fn idle_robot_frees_its_slot() {
        let admission = Admission::new(
            Config {
                robot_idle: Duration::from_millis(100),
                ..config()
            },
            Metrics::new(),
        );
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert_eq!(admission.check_at("arm-02", t0), Decision::Deny);
        let later = t0 + Duration::from_millis(150);
        assert_eq!(admission.check_at("arm-02", later), Decision::Admit);
        assert_eq!(admission.admitted_at(later), 1);
        assert_eq!(admission.check_at("arm-01", later), Decision::Deny);
    }

    #[test]
    fn a_live_robot_keeps_its_slot() {
        let admission = Admission::new(
            Config {
                robot_idle: Duration::from_millis(100),
                ..config()
            },
            Metrics::new(),
        );
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert_eq!(
            admission.check_at("arm-01", t0 + Duration::from_millis(80)),
            Decision::Admit
        );
        assert_eq!(
            admission.check_at("arm-02", t0 + Duration::from_millis(150)),
            Decision::Deny
        );
    }

    #[test]
    fn zero_idle_never_forgets() {
        let admission = Admission::new(config(), Metrics::new());
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert_eq!(
            admission.check_at("arm-02", t0 + Duration::from_secs(3600)),
            Decision::Deny
        );
        assert_eq!(admission.admitted_at(t0 + Duration::from_secs(3600)), 1);
    }

    #[test]
    fn sequence_must_increase() {
        let admission = Admission::new(config(), Metrics::new());
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert!(admission.accept_sequence_at("arm-01", 2, t0));
        assert!(!admission.accept_sequence_at("arm-01", 2, t0));
        assert!(!admission.accept_sequence_at("arm-01", 1, t0));
        assert!(admission.accept_sequence_at("arm-01", 3, t0));
    }

    #[test]
    fn sequence_jump_is_dropped() {
        let admission = Admission::new(
            Config {
                max_sequence_jump: 8,
                ..config()
            },
            Metrics::new(),
        );
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert!(admission.accept_sequence_at("arm-01", 2, t0));
        assert!(!admission.accept_sequence_at("arm-01", 11, t0));
        assert!(admission.accept_sequence_at("arm-01", 10, t0));
        assert!(admission.accept_sequence_at("arm-01", 11, t0));
    }

    #[test]
    fn zero_jump_never_caps() {
        let admission = Admission::new(
            Config {
                max_sequence_jump: 0,
                ..config()
            },
            Metrics::new(),
        );
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert!(admission.accept_sequence_at("arm-01", 2, t0));
        assert!(admission.accept_sequence_at("arm-01", 10_000, t0));
    }

    #[test]
    fn idle_forget_allows_sequence_to_restart() {
        let admission = Admission::new(
            Config {
                robot_idle: Duration::from_millis(100),
                warmup_robots: 2,
                ..config()
            },
            Metrics::new(),
        );
        let t0 = Instant::now();
        assert_eq!(admission.check_at("arm-01", t0), Decision::Admit);
        assert!(admission.accept_sequence_at("arm-01", 9, t0));
        let later = t0 + Duration::from_millis(150);
        assert_eq!(admission.check_at("arm-01", later), Decision::Admit);
        assert!(admission.accept_sequence_at("arm-01", 1, later));
    }
}
