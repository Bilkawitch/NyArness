use super::{looks_like_unified, vendor_name};
use crate::types::GpuSnapshot;
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::{Device, Nvml};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
    IDXGIFactory1,
};
use windows::core::Interface;

pub(crate) struct Platform {
    nvml: Option<Nvml>,
}

struct DxgiAdapterSample {
    name: String,
    vendor: String,
    is_unified: bool,
    vram_total: u64,
    local_used: u64,
    shared_total: u64,
    shared_used: u64,
}

struct NvmlSample {
    name: String,
    total: u64,
    used: u64,
    worker_used: Option<u64>,
    util_pct: Option<u32>,
    temp_c: Option<u32>,
    power_w: Option<f32>,
}

impl Platform {
    pub(crate) fn new() -> Self {
        Self {
            // NVML is optional: non-NVIDIA machines simply fail to initialize it.
            nvml: Nvml::init().ok(),
        }
    }

    pub(crate) fn sample(&mut self, worker_pid: Option<u32>) -> Vec<GpuSnapshot> {
        let adapters = enumerate_dxgi();
        let mut out = Vec::new();
        let Some(nvml) = self.nvml.as_ref() else {
            out.extend(adapters.into_iter().map(gpu_from_dxgi));
            return out;
        };

        let names = nvml_device_names(nvml);
        let mut used_nvml: Vec<usize> = Vec::new();

        for adapter in adapters {
            let mut gpu = gpu_from_dxgi(adapter);
            if gpu.vendor == "NVIDIA" {
                // DXGI and NVML ordinals do not always agree (hybrid laptops, displayless
                // GPUs), so match by name first and fall back to the first unused device.
                let by_name = names.iter().enumerate().find_map(|(i, name)| {
                    (!used_nvml.contains(&i))
                        .then_some((i, name.as_deref()))
                        .filter(|(_, n)| n.is_some_and(|n| same_name(n, &gpu.name)))
                        .map(|(i, _)| i)
                });
                let pick = by_name.or_else(|| (0..names.len()).find(|i| !used_nvml.contains(i)));
                if let Some(index) = pick {
                    used_nvml.push(index);
                    if let Some(sample) = nvml_sample(nvml, index as u32, worker_pid) {
                        gpu.name = sample.name;
                        gpu.is_unified = false;
                        gpu.vram_total = sample.total;
                        gpu.vram_used = sample.used;
                        gpu.vram_worker_used = sample.worker_used;
                        gpu.util_pct = sample.util_pct;
                        gpu.temp_c = sample.temp_c;
                        gpu.power_w = sample.power_w;
                    }
                }
            }
            out.push(gpu);
        }

        // If DXGI did not enumerate an NVIDIA GPU (or failed entirely), keep NVML devices.
        for index in 0..names.len() {
            if used_nvml.contains(&index) {
                continue;
            }
            if let Some(sample) = nvml_sample(nvml, index as u32, worker_pid) {
                out.push(GpuSnapshot {
                    index: 0,
                    name: sample.name,
                    vendor: "NVIDIA".into(),
                    is_unified: false,
                    vram_total: sample.total,
                    vram_used: sample.used,
                    vram_worker_used: sample.worker_used,
                    shared_total: 0,
                    shared_used: 0,
                    util_pct: sample.util_pct,
                    temp_c: sample.temp_c,
                    power_w: sample.power_w,
                });
            }
        }
        out
    }
}

fn gpu_from_dxgi(adapter: DxgiAdapterSample) -> GpuSnapshot {
    GpuSnapshot {
        index: 0,
        name: adapter.name,
        vendor: adapter.vendor,
        is_unified: adapter.is_unified,
        vram_total: adapter.vram_total,
        vram_used: adapter.local_used,
        vram_worker_used: None,
        shared_total: adapter.shared_total,
        shared_used: adapter.shared_used,
        util_pct: None,
        temp_c: None,
        power_w: None,
    }
}

fn enumerate_dxgi() -> Vec<DxgiAdapterSample> {
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    // Some Windows drivers expose the same integrated GPU once per display path with
    // different LUIDs. Deduplicate identical iGPU descriptors; keep discrete GPUs as-is
    // so multi-GPU machines still show every card.
    let mut seen_integrated: Vec<(u32, u32, u32, u64, u64)> = Vec::new();
    let mut ordinal = 0u32;
    loop {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(ordinal) }) else {
            break;
        };
        ordinal += 1;
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
            continue; // Microsoft Basic Render Driver and other software adapters
        }

        let name = utf16_name(&desc.Description);
        let vendor = vendor_name(desc.VendorId).to_owned();
        let vram_total = desc.DedicatedVideoMemory as u64;
        let shared_total = desc.SharedSystemMemory as u64;
        let is_unified = looks_like_unified(&vendor, vram_total, shared_total);
        if is_unified {
            let key = (
                desc.VendorId,
                desc.DeviceId,
                desc.SubSysId,
                vram_total,
                shared_total,
            );
            if seen_integrated.contains(&key) {
                continue;
            }
            seen_integrated.push(key);
        }
        let (local_used, shared_used) = match adapter.cast::<IDXGIAdapter3>() {
            Ok(adapter3) => {
                let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let local_used = if unsafe {
                    adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)
                }
                .is_ok()
                {
                    local.CurrentUsage
                } else {
                    0
                };
                let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let shared_used = if unsafe {
                    adapter3.QueryVideoMemoryInfo(
                        0,
                        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                        &mut non_local,
                    )
                }
                .is_ok()
                {
                    non_local.CurrentUsage
                } else {
                    0
                };
                (local_used, shared_used)
            }
            Err(_) => (0, 0),
        };

        out.push(DxgiAdapterSample {
            is_unified,
            name,
            vendor,
            vram_total,
            local_used,
            shared_total,
            shared_used,
        });
    }
    out
}

fn utf16_name(raw: &[u16]) -> String {
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    String::from_utf16_lossy(&raw[..end]).trim().to_owned()
}

fn same_name(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim())
}

fn nvml_device_names(nvml: &Nvml) -> Vec<Option<String>> {
    let count = nvml.device_count().unwrap_or(0);
    (0..count)
        .map(|i| nvml.device_by_index(i).ok().and_then(|d| d.name().ok()))
        .collect()
}

fn nvml_sample(nvml: &Nvml, index: u32, worker_pid: Option<u32>) -> Option<NvmlSample> {
    let device = nvml.device_by_index(index).ok()?;
    let name = device.name().ok()?;
    let memory = device.memory_info().ok()?;
    Some(NvmlSample {
        name,
        total: memory.total,
        used: memory.used,
        worker_used: worker_pid.and_then(|pid| nvml_worker_used(&device, pid)),
        util_pct: device.utilization_rates().ok().map(|u| u.gpu),
        temp_c: device.temperature(TemperatureSensor::Gpu).ok(),
        // NVML reports milliwatts.
        power_w: device.power_usage().ok().map(|mw| mw as f32 / 1000.0),
    })
}

fn nvml_worker_used(device: &Device<'_>, pid: u32) -> Option<u64> {
    let mut used: Option<u64> = None;
    let lists = [
        device.running_compute_processes().ok(),
        device.running_graphics_processes().ok(),
    ];
    for list in lists.into_iter().flatten() {
        for process in list {
            if process.pid != pid {
                continue;
            }
            // WDDM often reports Unavailable; the caller falls back to a telemetry delta.
            if let UsedGpuMemory::Used(bytes) = process.used_gpu_memory {
                used = Some(used.map_or(bytes, |current| current.max(bytes)));
            }
        }
    }
    used
}
