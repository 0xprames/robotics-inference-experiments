use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use tokio::sync::{mpsc, oneshot};
use tracing::info;

use crate::config::Config;
use crate::metrics::Metrics;
use crate::policy::{Policy, is_late, is_stale};
use crate::protocol::{ActionChunk, Observation};

pub enum ActOutcome {
    Chunk(ActionChunk),
    Late { robot_id: String, sequence: u64 },
}

struct Pending {
    observation: Observation,
    received_at: Instant,
    respond: oneshot::Sender<ActOutcome>,
}

#[derive(Clone)]
pub struct Batcher {
    tx: mpsc::Sender<Pending>,
}

impl Batcher {
    pub fn spawn(config: Config, policy: Arc<dyn Policy>, metrics: Metrics) -> Self {
        let (tx, rx) = mpsc::channel(config.queue_depth());
        tokio::spawn(run(rx, config, policy, metrics));
        Self { tx }
    }

    pub async fn submit(&self, observation: Observation) -> Result<ActOutcome, SubmitError> {
        let (respond, rx) = oneshot::channel();
        self.tx
            .try_send(Pending {
                observation,
                received_at: Instant::now(),
                respond,
            })
            .map_err(|_| SubmitError::Backpressure)?;
        rx.await.map_err(|_| SubmitError::Canceled)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    Backpressure,
    Canceled,
}

async fn run(
    mut rx: mpsc::Receiver<Pending>,
    config: Config,
    policy: Arc<dyn Policy>,
    metrics: Metrics,
) {
    loop {
        let Some(first) = rx.recv().await else {
            return;
        };
        let mut batch = vec![first];
        let mut window_end = tokio::time::Instant::now()
            + wait_for_deadline(
                batch[0].observation.deadline_at,
                Utc::now(),
                config.batch_window,
            );
        while batch.len() < config.max_batch() {
            match tokio::time::timeout_at(window_end, rx.recv()).await {
                Ok(Some(item)) => {
                    let item_end = tokio::time::Instant::now()
                        + wait_for_deadline(
                            item.observation.deadline_at,
                            Utc::now(),
                            config.batch_window,
                        );
                    if item_end < window_end {
                        window_end = item_end;
                    }
                    batch.push(item);
                }
                Ok(None) => break,
                Err(_) => break,
            }
        }
        dispatch(batch, &policy, &metrics, config.policy_timeout).await;
    }
}

async fn dispatch(
    batch: Vec<Pending>,
    policy: &Arc<dyn Policy>,
    metrics: &Metrics,
    policy_timeout: std::time::Duration,
) {
    let coalesced = coalesce(batch, metrics);
    let now = Utc::now();
    let mut ready = Vec::new();
    for pending in coalesced {
        if is_late(&pending.observation, now) {
            reply_late(pending, metrics);
            continue;
        }
        ready.push(pending);
    }
    if ready.is_empty() {
        return;
    }

    metrics.record_batch(ready.len());
    info!(robots = ready.len(), "batch");

    let timeout = ready
        .iter()
        .filter_map(|pending| {
            pending
                .observation
                .deadline_at
                .signed_duration_since(now)
                .to_std()
                .ok()
        })
        .min()
        .unwrap_or(std::time::Duration::ZERO)
        .min(policy_timeout);

    let observations: Vec<Observation> = ready
        .iter()
        .map(|pending| pending.observation.clone())
        .collect();
    let chunks = policy.infer_batch(&observations, timeout).await;
    let now = Utc::now();

    let mut by_robot: HashMap<String, ActionChunk> = chunks
        .into_iter()
        .filter(|chunk| !is_stale(chunk, now))
        .map(|chunk| (chunk.robot_id.clone(), chunk))
        .collect();
    let mut served = 0_usize;
    for pending in ready {
        match by_robot.remove(&pending.observation.robot_id) {
            Some(chunk) if !is_late(&pending.observation, Utc::now()) => {
                served += 1;
                let latency = pending.received_at.elapsed();
                metrics.record_serve(latency);
                let _ = pending.respond.send(ActOutcome::Chunk(chunk));
            }
            _ => reply_late(pending, metrics),
        }
    }
    if served == 0 {
        metrics.record_failure();
    }
}

fn coalesce(batch: Vec<Pending>, metrics: &Metrics) -> Vec<Pending> {
    let mut by_robot: HashMap<String, Pending> = HashMap::new();
    for pending in batch {
        match by_robot.remove(&pending.observation.robot_id) {
            None => {
                by_robot.insert(pending.observation.robot_id.clone(), pending);
            }
            Some(older) => {
                let (keep, drop) = if pending.observation.sequence >= older.observation.sequence {
                    (pending, older)
                } else {
                    (older, pending)
                };
                metrics.record_superseded();
                let _ = drop.respond.send(ActOutcome::Late {
                    robot_id: drop.observation.robot_id,
                    sequence: drop.observation.sequence,
                });
                by_robot.insert(keep.observation.robot_id.clone(), keep);
            }
        }
    }
    by_robot.into_values().collect()
}

fn wait_for_deadline(
    deadline_at: chrono::DateTime<Utc>,
    now: chrono::DateTime<Utc>,
    batch_window: std::time::Duration,
) -> std::time::Duration {
    let until = deadline_at
        .signed_duration_since(now)
        .to_std()
        .unwrap_or(std::time::Duration::ZERO);
    batch_window.min(until)
}

fn reply_late(pending: Pending, metrics: &Metrics) {
    metrics.record_drop();
    let _ = pending.respond.send(ActOutcome::Late {
        robot_id: pending.observation.robot_id,
        sequence: pending.observation.sequence,
    });
}

#[cfg(test)]
mod tests {
    use super::wait_for_deadline;
    use chrono::Utc;
    use std::time::Duration;

    #[test]
    fn window_does_not_outlive_the_deadline() {
        let now = Utc::now();
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(5),
                now,
                Duration::from_millis(80)
            ),
            Duration::from_millis(5)
        );
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(200),
                now,
                Duration::from_millis(8)
            ),
            Duration::from_millis(8)
        );
        assert_eq!(
            wait_for_deadline(
                now - chrono::Duration::milliseconds(1),
                now,
                Duration::from_millis(80)
            ),
            Duration::ZERO
        );
    }
}
