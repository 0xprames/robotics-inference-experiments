use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use crate::config::Config;
use crate::metrics::Metrics;

/// First `warmup_robots` are admitted freely. After that, a new robot_id is
/// refused until chunk p99 is at or under the configured budget.
#[derive(Clone, Debug)]
pub struct Admission {
    inner: Arc<Mutex<Inner>>,
    metrics: Metrics,
    config: Config,
}

#[derive(Debug, Default)]
struct Inner {
    robots: HashSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Admit,
    Deny,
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
        let mut inner = self.inner.lock().expect("admission lock");
        if inner.robots.contains(robot_id) {
            return Decision::Admit;
        }
        if inner.robots.len() < self.config.warmup_robots() {
            inner.robots.insert(robot_id.to_string());
            return Decision::Admit;
        }
        if self.metrics.sample_count() < self.config.min_samples {
            return Decision::Deny;
        }
        match self.metrics.p99() {
            Some(p99) if p99 <= self.config.admit_p99 => {
                inner.robots.insert(robot_id.to_string());
                Decision::Admit
            }
            _ => Decision::Deny,
        }
    }

    pub fn admitted(&self) -> usize {
        self.inner.lock().expect("admission lock").robots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission, Decision};
    use crate::config::Config;
    use crate::metrics::Metrics;
    use std::time::Duration;

    fn config() -> Config {
        Config {
            warmup_robots: 1,
            min_samples: 1,
            admit_p99: Duration::from_millis(10),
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
}
