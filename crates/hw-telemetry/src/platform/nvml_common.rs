use crate::types::GpuSnapshot;
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::{Device, Nvml};

pub(crate) type PciAddress = (u32, u32, u32);

pub(crate) struct NvmlDeviceInfo {
    pub(crate) name: Option<String>,
    pub(crate) pci: Option<PciAddress>,
}

pub(crate) struct NvmlSample {
    pub(crate) name: String,
    pub(crate) total: u64,
    pub(crate) used: u64,
    pub(crate) worker_used: Option<u64>,
    pub(crate) util_pct: Option<u32>,
    pub(crate) temp_c: Option<u32>,
    pub(crate) power_w: Option<f32>,
}

#[cfg(target_os = "windows")]
pub(crate) fn nvml_device_info(nvml: &Nvml) -> Vec<NvmlDeviceInfo> {
    let count = nvml.device_count().unwrap_or(0);
    (0..count)
        .map(|i| match nvml.device_by_index(i) {
            Ok(device) => {
                let name = device.name().ok();
                let pci = device.pci_info().ok().map(|info| {
                    let function = parse_pci_function(&info.bus_id).unwrap_or(0);
                    (info.bus, info.device, function)
                });
                NvmlDeviceInfo { name, pci }
            }
            Err(_) => NvmlDeviceInfo {
                name: None,
                pci: None,
            },
        })
        .collect()
}

#[cfg(any(target_os = "windows", test))]
pub(crate) fn parse_pci_function(bus_id: &str) -> Option<u32> {
    let (_, func) = bus_id.trim().rsplit_once('.')?;
    u32::from_str_radix(func, 16).ok()
}

pub(crate) fn nvml_sample(nvml: &Nvml, index: u32, worker_pid: Option<u32>) -> Option<NvmlSample> {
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

pub(crate) fn nvml_snapshot(
    nvml: &Nvml,
    index: u32,
    worker_pid: Option<u32>,
) -> Option<GpuSnapshot> {
    let sample = nvml_sample(nvml, index, worker_pid)?;
    Some(GpuSnapshot {
        index: 0,
        name: sample.name,
        vendor: "NVIDIA".into(),
        is_unified: false,
        vram_total: sample.total,
        vram_used: Some(sample.used),
        vram_worker_used: sample.worker_used,
        shared_total: 0,
        shared_used: None,
        util_pct: sample.util_pct,
        temp_c: sample.temp_c,
        power_w: sample.power_w,
    })
}

pub(crate) fn nvml_worker_used(device: &Device<'_>, pid: u32) -> Option<u64> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvml_pci_function() {
        assert_eq!(parse_pci_function("00000000:01:00.0"), Some(0));
        assert_eq!(parse_pci_function("0000:0A:00.2"), Some(2));
        assert_eq!(parse_pci_function("invalid"), None);
    }
}
