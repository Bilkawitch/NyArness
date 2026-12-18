//! Lightweight, synchronous hardware telemetry for NyArness.
//!
//! [`TelemetrySampler`] is cheap to call from a dedicated background thread every
//! 350-500 ms while the model is loading/generating, or every 1-2 s when idle.
//! The caller decides the cadence; nothing in this crate spawns threads or repaints UI.

mod platform;
pub mod types;

pub use types::{GpuSnapshot, HardwareSnapshot};

use std::time::{SystemTime, UNIX_EPOCH};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

/// Stateful sampler. Keep one instance per telemetry thread.
pub struct TelemetrySampler {
    sys: System,
    platform: platform::Platform,
    worker_pid: Option<u32>,
}

impl TelemetrySampler {
    /// Initializes OS handles and GPU backends. Missing GPU drivers are not an error;
    /// they simply produce fewer GPU entries.
    pub fn new() -> Result<Self, sysinfo::Error> {
        let mut sys = System::new()?;
        sys.refresh_memory();
        // Seed the CPU counters so the first real sample has a delta to work with.
        sys.refresh_cpu_usage();
        Ok(Self {
            sys,
            platform: platform::Platform::new(),
            worker_pid: None,
        })
    }

    /// Process id of the active inference worker, used for `worker_rss` and
    /// `vram_worker_used`. Set to `None` when no sidecar is running.
    pub fn set_worker_pid(&mut self, pid: Option<u32>) {
        self.worker_pid = pid;
    }

    pub fn worker_pid(&self) -> Option<u32> {
        self.worker_pid
    }

    /// Takes one snapshot. Call this from a single telemetry thread at the desired cadence.
    pub fn sample(&mut self) -> HardwareSnapshot {
        self.sys.refresh_memory();
        self.sys.refresh_cpu_usage();

        let worker_rss = self.worker_pid.and_then(|pid| {
            let pid = Pid::from_u32(pid);
            self.sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[pid]),
                true,
                ProcessRefreshKind::nothing().with_memory(),
            );
            self.sys.process(pid).map(|process| process.memory())
        });

        let mut gpus = self.platform.sample(self.worker_pid);
        for (index, gpu) in gpus.iter_mut().enumerate() {
            gpu.index = index;
        }

        HardwareSnapshot {
            timestamp_ms: now_ms(),
            ram_total: self.sys.total_memory(),
            ram_used: self.sys.used_memory(),
            ram_available: self.sys.available_memory(),
            worker_rss,
            cpu_util_pct: self.sys.global_cpu_usage(),
            gpus,
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_reports_memory_cpu_and_current_process() {
        let mut sampler = TelemetrySampler::new().expect("sysinfo init");
        sampler.set_worker_pid(Some(std::process::id()));
        let first = sampler.sample();
        assert!(first.timestamp_ms > 0);
        assert!(first.ram_total > 0, "RAM total must be positive");
        assert!(first.ram_used <= first.ram_total);
        assert!(first.ram_available <= first.ram_total);
        assert!(first.cpu_util_pct.is_finite());
        assert!(
            first.worker_rss.is_some_and(|rss| rss > 0),
            "current process RSS should be visible"
        );

        let second = sampler.sample();
        assert!(second.ram_total > 0);
        for (i, gpu) in second.gpus.iter().enumerate() {
            assert_eq!(gpu.index, i);
            assert!(!gpu.name.is_empty());
            assert!(!gpu.vendor.is_empty());
        }
    }

    #[test]
    fn bogus_worker_pid_is_ignored() {
        let mut sampler = TelemetrySampler::new().expect("sysinfo init");
        sampler.set_worker_pid(Some(u32::MAX));
        let snapshot = sampler.sample();
        assert!(snapshot.worker_rss.is_none());
    }
}
