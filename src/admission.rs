use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::config::Config;
use crate::metrics::Metrics;

/// First `warmup_robots` are admitted freely. After that, a new robot_id is
/// refused until chunk p99 is at or under the configured budget. A robot that
/// goes silent for `robot_idle` is forgotten so its slot can be reused.
#[derive(Clone, Debug)]
pub struct Admission {
    inner: Arc<Mutex<Inner>>,
    metrics: Metrics,
    config: Config,
}

#[derive(Debug, Default)]
struct Inner {
    last_seen: HashMap<String, Instant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Admit,
    Deny,
}

fn forget_idle(last_seen: &mut HashMap<String, Instant>, idle: std::time::Duration, now: Instant) {
    if idle.is_zero() {
        return;
    }
    last_seen.retain(|_, seen| now.saturating_duration_since(*seen) < idle);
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
        forget_idle(&mut inner.last_seen, self.config.robot_idle, now);
        if inner.last_seen.contains_key(robot_id) {
            inner.last_seen.insert(robot_id.to_string(), now);
            return Decision::Admit;
        }
        if inner.last_seen.len() < self.config.warmup_robots() {
            inner.last_seen.insert(robot_id.to_string(), now);
            return Decision::Admit;
        }
        if self.metrics.sample_count() < self.config.min_samples {
            return Decision::Deny;
        }
        match self.metrics.p99() {
            Some(p99) if p99 <= self.config.admit_p99 => {
                inner.last_seen.insert(robot_id.to_string(), now);
                Decision::Admit
            }
            _ => Decision::Deny,
        }
    }

    pub fn admitted(&self) -> usize {
        self.admitted_at(Instant::now())
    }

    pub fn admitted_at(&self, now: Instant) -> usize {
        let mut inner = self.inner.lock().expect("admission lock");
        forget_idle(&mut inner.last_seen, self.config.robot_idle, now);
        inner.last_seen.len()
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
}
