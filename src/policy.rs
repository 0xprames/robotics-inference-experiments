use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Duration as ChronoDuration, Utc};

use crate::protocol::{ActionChunk, ActionStep, Observation};

pub fn is_late(observation: &Observation, now: DateTime<Utc>) -> bool {
    now >= observation.deadline_at
}

pub fn hold_chunk(observation: &Observation) -> ActionChunk {
    let horizon = ChronoDuration::milliseconds(50);
    let joints = if observation.proprioception.joint_positions.is_empty() {
        vec![0.0]
    } else {
        observation.proprioception.joint_positions.clone()
    };
    ActionChunk {
        robot_id: observation.robot_id.clone(),
        in_response_to_sequence: observation.sequence,
        valid_until: observation.captured_at + horizon,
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
mod tests {
    use chrono::{Duration, Utc};

    use super::{hold_chunk, is_late};
    use crate::protocol::{Observation, Proprioception};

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
    fn hold_chunk_copies_joints() {
        let chunk = hold_chunk(&observation(false));
        assert_eq!(chunk.steps[0].joint_positions, vec![1.0, 2.0]);
        assert_eq!(chunk.in_response_to_sequence, 7);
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
