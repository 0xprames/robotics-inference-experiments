use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::Utc;
use tokio::sync::{Notify, oneshot};
use tracing::info;

use crate::config::Config;
use crate::metrics::Metrics;
use crate::policy::{Policy, fail_closed, trim_chunk};
use crate::protocol::{ActionChunk, Observation, need_by};

pub enum ActOutcome {
    Chunk(ActionChunk),
    Late { robot_id: String, sequence: u64 },
}

struct Pending {
    observation: Observation,
    received_at: Instant,
    respond: oneshot::Sender<ActOutcome>,
}

struct Queue {
    items: HashMap<String, Pending>,
}

struct Shared {
    queue: Mutex<Queue>,
    notify: Notify,
}

#[derive(Clone)]
pub struct Batcher {
    shared: Arc<Shared>,
    metrics: Metrics,
    queue_depth: usize,
}

impl Batcher {
    pub fn spawn(config: Config, policy: Arc<dyn Policy>, metrics: Metrics) -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                items: HashMap::new(),
            }),
            notify: Notify::new(),
        });
        let worker = Arc::clone(&shared);
        tokio::spawn(run(
            worker,
            config.clone(),
            Arc::clone(&policy),
            metrics.clone(),
        ));
        Self {
            shared,
            metrics,
            queue_depth: config.queue_depth(),
        }
    }

    pub async fn submit(&self, observation: Observation) -> Result<ActOutcome, SubmitError> {
        let (respond, rx) = oneshot::channel();
        let robot_id = observation.robot_id.clone();
        let pending = Pending {
            observation,
            received_at: Instant::now(),
            respond,
        };
        {
            let mut queue = self.shared.queue.lock().expect("batcher lock");
            if !queue.items.contains_key(&robot_id) && queue.items.len() >= self.queue_depth {
                return Err(SubmitError::Backpressure);
            }
            if let Some(older) = queue.items.insert(robot_id, pending) {
                self.metrics.record_superseded();
                let _ = older.respond.send(ActOutcome::Late {
                    robot_id: older.observation.robot_id,
                    sequence: older.observation.sequence,
                });
            }
        }
        self.shared.notify.notify_waiters();
        rx.await.map_err(|_| SubmitError::Canceled)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    Backpressure,
    Canceled,
}

async fn run(shared: Arc<Shared>, config: Config, policy: Arc<dyn Policy>, metrics: Metrics) {
    loop {
        let window_end = loop {
            let notified = shared.notify.notified();
            let end = {
                let queue = shared.queue.lock().expect("batcher lock");
                if queue.items.is_empty() {
                    None
                } else {
                    Some(window_close(
                        &queue.items,
                        config.batch_window,
                        config.radio_budget,
                    ))
                }
            };
            match end {
                Some(end) => break end,
                None => notified.await,
            }
        };
        wait_window(
            &shared,
            window_end,
            config.batch_window,
            config.radio_budget,
        )
        .await;
        let batch = {
            let mut queue = shared.queue.lock().expect("batcher lock");
            take_batch(&mut queue, config.max_batch())
        };
        if batch.is_empty() {
            continue;
        }
        dispatch(
            batch,
            &policy,
            &metrics,
            config.policy_timeout,
            config.radio_budget,
            config.max_age,
            config.max_horizon,
            config.max_joints(),
            config.max_steps(),
        )
        .await;
    }
}

async fn wait_window(
    shared: &Shared,
    mut window_end: tokio::time::Instant,
    batch_window: std::time::Duration,
    radio_budget: std::time::Duration,
) {
    loop {
        match tokio::time::timeout_at(window_end, shared.notify.notified()).await {
            Ok(()) => {
                let queue = shared.queue.lock().expect("batcher lock");
                if queue.items.is_empty() {
                    return;
                }
                let tighter = window_close(&queue.items, batch_window, radio_budget);
                if tighter < window_end {
                    window_end = tighter;
                }
            }
            Err(_) => return,
        }
    }
}

fn window_close(
    items: &HashMap<String, Pending>,
    batch_window: std::time::Duration,
    radio_budget: std::time::Duration,
) -> tokio::time::Instant {
    let now = tokio::time::Instant::now();
    let utc = Utc::now();
    items
        .values()
        .map(|pending| {
            now + wait_for_deadline(
                need_by(&pending.observation),
                utc,
                batch_window,
                radio_budget,
            )
        })
        .min()
        .unwrap_or(now)
}

fn take_batch(queue: &mut Queue, max_batch: usize) -> Vec<Pending> {
    let mut all: Vec<Pending> = queue.items.drain().map(|(_, pending)| pending).collect();
    all.sort_by(|a, b| {
        need_by(&a.observation)
            .cmp(&need_by(&b.observation))
            .then_with(|| a.observation.deadline_at.cmp(&b.observation.deadline_at))
            .then_with(|| a.received_at.cmp(&b.received_at))
    });
    if all.len() <= max_batch {
        return all;
    }
    let rest = all.split_off(max_batch);
    for pending in rest {
        queue
            .items
            .insert(pending.observation.robot_id.clone(), pending);
    }
    all
}

async fn dispatch(
    batch: Vec<Pending>,
    policy: &Arc<dyn Policy>,
    metrics: &Metrics,
    policy_timeout: std::time::Duration,
    radio_budget: std::time::Duration,
    max_age: std::time::Duration,
    max_horizon: std::time::Duration,
    max_joints: usize,
    max_steps: usize,
) {
    let coalesced = coalesce(batch, metrics);
    let now = Utc::now();
    let mut ready = Vec::new();
    for pending in coalesced {
        if fail_closed(&pending.observation, now, max_age, max_horizon) {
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
        .map(|pending| remaining_for_gpu(pending.observation.deadline_at, now, radio_budget))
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
        .filter_map(|chunk| trim_chunk(chunk, now, radio_budget, max_joints, max_steps))
        .map(|chunk| (chunk.robot_id.clone(), chunk))
        .collect();
    let mut served = 0_usize;
    for pending in ready {
        match by_robot.remove(&pending.observation.robot_id) {
            Some(chunk) if !fail_closed(&pending.observation, Utc::now(), max_age, max_horizon) => {
                match trim_chunk(chunk, Utc::now(), radio_budget, max_joints, max_steps) {
                    Some(chunk) => {
                        served += 1;
                        let latency = pending.received_at.elapsed();
                        metrics.record_serve(latency);
                        let _ = pending.respond.send(ActOutcome::Chunk(chunk));
                    }
                    None => reply_late(pending, metrics),
                }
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

fn remaining_for_gpu(
    deadline_at: chrono::DateTime<Utc>,
    now: chrono::DateTime<Utc>,
    radio_budget: std::time::Duration,
) -> std::time::Duration {
    deadline_at
        .signed_duration_since(now)
        .to_std()
        .unwrap_or(std::time::Duration::ZERO)
        .saturating_sub(radio_budget)
}

fn wait_for_deadline(
    deadline_at: chrono::DateTime<Utc>,
    now: chrono::DateTime<Utc>,
    batch_window: std::time::Duration,
    radio_budget: std::time::Duration,
) -> std::time::Duration {
    batch_window.min(remaining_for_gpu(deadline_at, now, radio_budget))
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
    use super::{Pending, Queue, take_batch, wait_for_deadline};
    use chrono::Utc;
    use std::collections::HashMap;
    use std::time::{Duration, Instant};
    use tokio::sync::oneshot;

    use crate::protocol::{Observation, Proprioception, need_by};

    fn pending(
        robot_id: &str,
        deadline_at: chrono::DateTime<Utc>,
        received_at: Instant,
    ) -> Pending {
        let (respond, _) = oneshot::channel();
        Pending {
            observation: Observation {
                robot_id: robot_id.into(),
                sequence: 1,
                captured_at: deadline_at,
                deadline_at,
                last_interval_ms: 0,
                cameras: Vec::new(),
                proprioception: Proprioception::default(),
            },
            received_at,
            respond,
        }
    }

    #[test]
    fn window_does_not_outlive_the_deadline() {
        let now = Utc::now();
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(5),
                now,
                Duration::from_millis(80),
                Duration::ZERO
            ),
            Duration::from_millis(5)
        );
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(200),
                now,
                Duration::from_millis(8),
                Duration::ZERO
            ),
            Duration::from_millis(8)
        );
        assert_eq!(
            wait_for_deadline(
                now - chrono::Duration::milliseconds(1),
                now,
                Duration::from_millis(80),
                Duration::ZERO
            ),
            Duration::ZERO
        );
    }

    #[test]
    fn window_reserves_the_radio_hop() {
        let now = Utc::now();
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(40),
                now,
                Duration::from_millis(80),
                Duration::from_millis(30)
            ),
            Duration::from_millis(10)
        );
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(20),
                now,
                Duration::from_millis(80),
                Duration::from_millis(20)
            ),
            Duration::ZERO
        );
        assert_eq!(
            wait_for_deadline(
                now + chrono::Duration::milliseconds(200),
                now,
                Duration::from_millis(8),
                Duration::from_millis(12)
            ),
            Duration::from_millis(8)
        );
    }

    #[test]
    fn take_batch_picks_the_tightest_deadline() {
        let t0 = Instant::now();
        let now = Utc::now();
        let mut queue = Queue {
            items: HashMap::new(),
        };
        queue.items.insert(
            "slack".into(),
            pending("slack", now + chrono::Duration::milliseconds(200), t0),
        );
        queue.items.insert(
            "later".into(),
            pending(
                "later",
                now + chrono::Duration::milliseconds(80),
                t0 + Duration::from_millis(5),
            ),
        );
        queue.items.insert(
            "tight".into(),
            pending(
                "tight",
                now + chrono::Duration::milliseconds(20),
                t0 + Duration::from_millis(10),
            ),
        );
        let batch = take_batch(&mut queue, 2);
        let ids: Vec<&str> = batch
            .iter()
            .map(|pending| pending.observation.robot_id.as_str())
            .collect();
        assert_eq!(ids, ["tight", "later"]);
        assert_eq!(queue.items.len(), 1);
        assert!(queue.items.contains_key("slack"));
    }

    #[test]
    fn window_closes_on_the_execution_interval() {
        let now = Utc::now();
        let observation = Observation {
            robot_id: "arm-01".into(),
            sequence: 1,
            captured_at: now,
            deadline_at: now + chrono::Duration::milliseconds(200),
            last_interval_ms: 20,
            cameras: Vec::new(),
            proprioception: Proprioception::default(),
        };
        assert_eq!(
            wait_for_deadline(
                need_by(&observation),
                now,
                Duration::from_millis(80),
                Duration::ZERO
            ),
            Duration::from_millis(20)
        );
    }

    #[test]
    fn take_batch_picks_the_soonest_need() {
        let t0 = Instant::now();
        let now = Utc::now();
        let captured = now;
        let far = now + chrono::Duration::milliseconds(200);
        let mut queue = Queue {
            items: HashMap::new(),
        };
        queue.items.insert(
            "slack".into(),
            Pending {
                observation: Observation {
                    robot_id: "slack".into(),
                    sequence: 1,
                    captured_at: captured,
                    deadline_at: far,
                    last_interval_ms: 0,
                    cameras: Vec::new(),
                    proprioception: Proprioception::default(),
                },
                received_at: t0,
                respond: oneshot::channel().0,
            },
        );
        queue.items.insert(
            "later".into(),
            Pending {
                observation: Observation {
                    robot_id: "later".into(),
                    sequence: 1,
                    captured_at: captured,
                    deadline_at: now + chrono::Duration::milliseconds(80),
                    last_interval_ms: 0,
                    cameras: Vec::new(),
                    proprioception: Proprioception::default(),
                },
                received_at: t0 + Duration::from_millis(5),
                respond: oneshot::channel().0,
            },
        );
        queue.items.insert(
            "need".into(),
            Pending {
                observation: Observation {
                    robot_id: "need".into(),
                    sequence: 1,
                    captured_at: captured,
                    deadline_at: far,
                    last_interval_ms: 20,
                    cameras: Vec::new(),
                    proprioception: Proprioception::default(),
                },
                received_at: t0 + Duration::from_millis(10),
                respond: oneshot::channel().0,
            },
        );
        let batch = take_batch(&mut queue, 2);
        let ids: Vec<&str> = batch
            .iter()
            .map(|pending| pending.observation.robot_id.as_str())
            .collect();
        assert_eq!(ids, ["need", "later"]);
        assert!(queue.items.contains_key("slack"));
    }
}
