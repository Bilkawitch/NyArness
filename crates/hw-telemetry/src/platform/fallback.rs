use crate::types::GpuSnapshot;

/// macOS and other platforms currently report RAM/CPU/worker RSS only. A Metal
/// unified-memory backend can be added here without touching the sampler API.
pub(crate) struct Platform;

impl Platform {
    pub(crate) fn new() -> Self {
        Self
    }

    pub(crate) fn sample(&mut self, _worker_pid: Option<u32>) -> Vec<GpuSnapshot> {
        Vec::new()
    }
}
