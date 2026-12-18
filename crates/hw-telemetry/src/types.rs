//! Snapshot types. All memory values are bytes; all timestamps are Unix milliseconds.

#[derive(Debug, Clone, PartialEq)]
pub struct GpuSnapshot {
    pub index: usize,
    pub name: String,
    /// `"NVIDIA"`, `"AMD"`, `"Intel"`, `"Apple"`, `"Qualcomm"` or `"Unknown"`.
    pub vendor: String,
    /// `true` for APUs / integrated GPUs sharing system RAM. Never add a unified GPU's
    /// `vram_*` to `ram_*`: draw one shared pool instead.
    pub is_unified: bool,
    /// Dedicated VRAM (or the unified pool's carve-out reported by the OS/driver).
    pub vram_total: u64,
    /// Total VRAM currently in use by the whole system (OS, browser, games, our worker).
    /// `None` when the OS/driver does not expose a system-wide counter (never falls back
    /// to this GUI process's own usage).
    pub vram_used: Option<u64>,
    /// VRAM attributed specifically to the NyArness worker process. NVML only today;
    /// `None` means "not attributable" (e.g. WDDM, AMD/Intel), not zero.
    pub vram_worker_used: Option<u64>,
    /// DXGI `SharedSystemMemory` on Windows / GTT size on Linux.
    pub shared_total: u64,
    /// System-wide shared GPU memory in use. `None` when no system-wide counter is available.
    pub shared_used: Option<u64>,
    pub util_pct: Option<u32>,
    pub temp_c: Option<u32>,
    pub power_w: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HardwareSnapshot {
    pub timestamp_ms: u64,
    pub ram_total: u64,
    pub ram_used: u64,
    pub ram_available: u64,
    /// Resident memory of the active worker process, if one is registered.
    pub worker_rss: Option<u64>,
    pub cpu_util_pct: f32,
    pub gpus: Vec<GpuSnapshot>,
}
