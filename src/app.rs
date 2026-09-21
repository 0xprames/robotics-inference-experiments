use std::sync::Arc;

use crate::admission::Admission;
use crate::batcher::Batcher;
use crate::config::Config;
use crate::metrics::Metrics;
use crate::policy::Policy;

#[derive(Clone)]
pub struct App {
    pub(crate) batcher: Batcher,
    pub(crate) metrics: Metrics,
    pub(crate) admission: Admission,
    pub(crate) policy: Arc<dyn Policy>,
    pub(crate) config: Config,
}

impl App {
    pub fn new(config: Config, policy: Arc<dyn Policy>) -> Self {
        let metrics = Metrics::new();
        let admission = Admission::new(config.clone(), metrics.clone());
        let batcher = Batcher::spawn(config.clone(), Arc::clone(&policy), metrics.clone());
        Self {
            batcher,
            metrics,
            admission,
            policy,
            config,
        }
    }
}
