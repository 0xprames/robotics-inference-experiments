use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};

use crate::protocol::{ActionChunk, ActionStep, Observation, check_chunk};

/// Late if the deadline has passed, or `captured_at` is in the future (clock skew).
pub fn is_late(observation: &Observation, now: DateTime<Utc>) -> bool {
    now >= observation.deadline_at || observation.captured_at > now
}

/// Aged if `captured_at` is older than `max_age`. Zero `max_age` never ages out.
pub fn is_too_old(observation: &Observation, now: DateTime<Utc>, max_age: Duration) -> bool {
    if max_age.is_zero() {
        return false;
    }
    now.signed_duration_since(observation.captured_at)
        .to_std()
        .is_ok_and(|age| age > max_age)
}

/// Drop if late, skewed, older than `max_age`, or farther than `max_horizon`.
pub fn fail_closed(
    observation: &Observation,
    now: DateTime<Utc>,
    max_age: Duration,
    max_horizon: Duration,
) -> bool {
    is_late(observation, now)
        || is_too_old(observation, now, max_age)
        || is_too_far(observation, now, max_horizon)
}

/// Far if `deadline_at` is farther than `max_horizon`. Zero `max_horizon` never caps.
pub fn is_too_far(observation: &Observation, now: DateTime<Utc>, max_horizon: Duration) -> bool {
    if max_horizon.is_zero() {
        return false;
    }
    observation
        .deadline_at
        .signed_duration_since(now)
        .to_std()
        .is_ok_and(|horizon| horizon > max_horizon)
}

pub fn is_stale(chunk: &ActionChunk, now: DateTime<Utc>) -> bool {
    is_stale_after_hop(chunk, now, Duration::ZERO)
}

/// Drop a chunk that would expire on the hop. `radio` of zero is `is_stale`.
pub fn is_stale_after_hop(chunk: &ActionChunk, now: DateTime<Utc>, radio: Duration) -> bool {
    match chrono::Duration::from_std(radio) {
        Ok(hop) => now + hop >= chunk.valid_until,
        Err(_) => true,
    }
}

/// Keep the prefix of steps that fit before `valid_until` minus radio. Empty is None.
pub fn trim_chunk(
    mut chunk: ActionChunk,
    now: DateTime<Utc>,
    radio: Duration,
    max_joints: usize,
    max_steps: usize,
) -> Option<ActionChunk> {
    if is_stale_after_hop(&chunk, now, radio) {
        return None;
    }
    let budget = chunk
        .valid_until
        .signed_duration_since(now)
        .to_std()
        .unwrap_or(Duration::ZERO)
        .saturating_sub(radio);
    let mut used = Duration::ZERO;
    let mut keep = Vec::new();
    for step in chunk.steps {
        let step_dur = Duration::from_millis(u64::from(step.duration_ms));
        if used.saturating_add(step_dur) > budget {
            break;
        }
        used = used.saturating_add(step_dur);
        keep.push(step);
        if keep.len() == max_steps {
            break;
        }
    }
    if keep.is_empty() {
        return None;
    }
    chunk.steps = keep;
    check_chunk(&chunk, max_joints, max_steps).ok()?;
    Some(chunk)
}

pub fn hold_chunk(observation: &Observation) -> ActionChunk {
    let joints = if observation.proprioception.joint_positions.is_empty() {
        vec![0.0]
    } else {
        observation.proprioception.joint_positions.clone()
    };
    ActionChunk {
        robot_id: observation.robot_id.clone(),
        in_response_to_sequence: observation.sequence,
        valid_until: observation.deadline_at,
        steps: vec![ActionStep {
            joint_positions: joints,
            duration_ms: 50,
        }],
    }
}

/// One batched forward. The hold policy copies joints; a VLA sidecar replaces this.
#[async_trait]
pub trait Policy: Send + Sync + 'static {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        timeout: Duration,
    ) -> Vec<ActionChunk>;
    async fn ready(&self) -> bool {
        true
    }
}

#[derive(Clone, Debug, Default)]
pub struct HoldPolicy {
    /// Test hook. Production stays at zero.
    pub delay: Duration,
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct GatePolicy {
    pub entered: std::sync::Arc<tokio::sync::Notify>,
    pub hold: std::sync::Arc<tokio::sync::Mutex<()>>,
}

#[async_trait]
impl Policy for HoldPolicy {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        timeout: Duration,
    ) -> Vec<ActionChunk> {
        if self.delay > timeout {
            return Vec::new();
        }
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        observations.iter().map(hold_chunk).collect()
    }
}

#[cfg(test)]
#[async_trait]
impl Policy for GatePolicy {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        _timeout: Duration,
    ) -> Vec<ActionChunk> {
        self.entered.notify_one();
        let _guard = self.hold.lock().await;
        observations.iter().map(hold_chunk).collect()
    }
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct RecordPolicy {
    pub entered: std::sync::Arc<tokio::sync::Notify>,
    pub hold: std::sync::Arc<tokio::sync::Mutex<()>>,
    pub order: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

#[cfg(test)]
#[async_trait]
impl Policy for RecordPolicy {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        _timeout: Duration,
    ) -> Vec<ActionChunk> {
        {
            let mut order = self.order.lock().expect("order");
            for observation in observations {
                order.push(observation.robot_id.clone());
            }
        }
        self.entered.notify_one();
        let _guard = self.hold.lock().await;
        observations.iter().map(hold_chunk).collect()
    }
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct LongChunkPolicy {
    pub steps: usize,
    pub duration_ms: u32,
}

#[cfg(test)]
#[async_trait]
impl Policy for LongChunkPolicy {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        _timeout: Duration,
    ) -> Vec<ActionChunk> {
        observations
            .iter()
            .map(|observation| {
                let mut chunk = hold_chunk(observation);
                let joints = chunk.steps[0].joint_positions.clone();
                chunk.steps = (0..self.steps)
                    .map(|_| ActionStep {
                        joint_positions: joints.clone(),
                        duration_ms: self.duration_ms,
                    })
                    .collect();
                chunk
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use chrono::{Duration, Utc};

    use super::{hold_chunk, is_late, is_stale};
    use crate::protocol::{ActionStep, Observation, Proprioception};

    fn observation(late: bool) -> Observation {
        let now = Utc::now();
        let deadline = if late {
            now - Duration::seconds(1)
        } else {
            now + Duration::milliseconds(200)
        };
        Observation {
            robot_id: "arm-01".into(),
            sequence: 7,
            captured_at: now,
            deadline_at: deadline,
            last_interval_ms: 0,
            cameras: Vec::new(),
            proprioception: Proprioception {
                joint_positions: vec![1.0, 2.0],
                ..Proprioception::default()
            },
        }
    }

    #[test]
    fn late_observation_is_dropped() {
        assert!(is_late(&observation(true), Utc::now()));
    }

    #[test]
    fn on_time_observation_is_not_dropped() {
        assert!(!is_late(&observation(false), Utc::now()));
    }

    #[test]
    fn future_captured_at_is_dropped() {
        let now = Utc::now();
        let mut observation = observation(false);
        observation.captured_at = now + Duration::seconds(1);
        observation.deadline_at = now + Duration::seconds(5);
        assert!(is_late(&observation, now));
    }

    #[test]
    fn old_captured_at_is_dropped() {
        let now = Utc::now();
        let mut observation = observation(false);
        observation.captured_at = now - Duration::milliseconds(50);
        observation.deadline_at = now + Duration::seconds(1);
        assert!(!is_late(&observation, now));
        assert!(super::is_too_old(
            &observation,
            now,
            std::time::Duration::from_millis(20)
        ));
        assert!(!super::is_too_old(
            &observation,
            now,
            std::time::Duration::from_millis(80)
        ));
        assert!(!super::is_too_old(
            &observation,
            now,
            std::time::Duration::ZERO
        ));
        assert!(super::fail_closed(
            &observation,
            now,
            std::time::Duration::from_millis(20),
            std::time::Duration::ZERO
        ));
    }

    #[test]
    fn far_deadline_is_dropped() {
        let now = Utc::now();
        let mut observation = observation(false);
        observation.captured_at = now;
        observation.deadline_at = now + Duration::seconds(5);
        assert!(!is_late(&observation, now));
        assert!(super::is_too_far(
            &observation,
            now,
            std::time::Duration::from_millis(250)
        ));
        assert!(!super::is_too_far(
            &observation,
            now,
            std::time::Duration::from_secs(10)
        ));
        assert!(!super::is_too_far(
            &observation,
            now,
            std::time::Duration::ZERO
        ));
        assert!(super::fail_closed(
            &observation,
            now,
            std::time::Duration::ZERO,
            std::time::Duration::from_millis(250)
        ));
    }

    #[test]
    fn hold_chunk_copies_joints() {
        let chunk = hold_chunk(&observation(false));
        assert_eq!(chunk.steps[0].joint_positions, vec![1.0, 2.0]);
        assert_eq!(chunk.in_response_to_sequence, 7);
        assert!(!is_stale(&chunk, Utc::now()));
    }

    #[test]
    fn stale_chunk_is_not_applied() {
        let mut chunk = hold_chunk(&observation(false));
        chunk.valid_until = Utc::now() - Duration::seconds(1);
        assert!(is_stale(&chunk, Utc::now()));
    }

    #[test]
    fn hop_budget_makes_a_tight_chunk_stale() {
        let mut chunk = hold_chunk(&observation(false));
        let now = Utc::now();
        chunk.valid_until = now + Duration::milliseconds(20);
        assert!(!is_stale(&chunk, now));
        assert!(super::is_stale_after_hop(
            &chunk,
            now,
            std::time::Duration::from_millis(30)
        ));
        assert!(!super::is_stale_after_hop(
            &chunk,
            now,
            std::time::Duration::from_millis(10)
        ));
        assert!(!super::is_stale_after_hop(
            &chunk,
            now,
            std::time::Duration::ZERO
        ));
    }

    #[test]
    fn trim_keeps_only_steps_that_fit() {
        let now = Utc::now();
        let mut chunk = hold_chunk(&observation(false));
        chunk.valid_until = now + Duration::milliseconds(80);
        chunk.steps = vec![
            ActionStep {
                joint_positions: vec![1.0],
                duration_ms: 50,
            },
            ActionStep {
                joint_positions: vec![2.0],
                duration_ms: 50,
            },
            ActionStep {
                joint_positions: vec![3.0],
                duration_ms: 50,
            },
        ];
        let trimmed = super::trim_chunk(chunk, now, std::time::Duration::ZERO, 32, 16).unwrap();
        assert_eq!(trimmed.steps.len(), 1);
        assert_eq!(trimmed.steps[0].joint_positions, vec![1.0]);
    }

    #[test]
    fn trim_drops_when_the_first_step_cannot_fit() {
        let now = Utc::now();
        let mut chunk = hold_chunk(&observation(false));
        chunk.valid_until = now + Duration::milliseconds(20);
        chunk.steps[0].duration_ms = 50;
        assert!(super::trim_chunk(chunk, now, std::time::Duration::ZERO, 32, 16).is_none());
    }

    #[test]
    fn trim_caps_step_count() {
        let now = Utc::now();
        let mut chunk = hold_chunk(&observation(false));
        chunk.valid_until = now + Duration::seconds(1);
        chunk.steps = (0..8)
            .map(|i| ActionStep {
                joint_positions: vec![i as f32],
                duration_ms: 10,
            })
            .collect();
        let trimmed = super::trim_chunk(chunk, now, std::time::Duration::ZERO, 32, 3).unwrap();
        assert_eq!(trimmed.steps.len(), 3);
        assert_eq!(trimmed.steps[2].joint_positions, vec![2.0]);
    }

    #[test]
    fn trim_drops_non_finite_joints() {
        let now = Utc::now();
        let mut chunk = hold_chunk(&observation(false));
        chunk.valid_until = now + Duration::seconds(1);
        chunk.steps[0].joint_positions = vec![f32::NAN];
        assert!(super::trim_chunk(chunk, now, std::time::Duration::ZERO, 32, 16).is_none());
    }

    #[test]
    fn observation_json_has_no_upstream_field() {
        let value = serde_json::to_value(observation(false)).unwrap();
        assert!(value.get("upstream").is_none());
        assert!(
            serde_json::from_value::<Observation>(serde_json::json!({
                "robot_id": "arm-01",
                "sequence": 1,
                "captured_at": "2026-09-17T00:00:00Z",
                "deadline_at": "2026-09-17T00:00:01Z",
                "upstream": "https://hosted-policy.example"
            }))
            .is_err()
        );
    }
}
