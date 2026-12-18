use super::{looks_like_unified, vendor_name};
use crate::types::GpuSnapshot;
use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::{Device, Nvml};
use std::fs;
use std::path::{Path, PathBuf};

const DRM_ROOT: &str = "/sys/class/drm";

pub(crate) struct Platform {
    nvml: Option<Nvml>,
}

impl Platform {
    pub(crate) fn new() -> Self {
        Self {
            nvml: Nvml::init().ok(),
        }
    }

    pub(crate) fn sample(&mut self, worker_pid: Option<u32>) -> Vec<GpuSnapshot> {
        let mut out = Vec::new();

        if let Some(nvml) = self.nvml.as_ref() {
            let count = nvml.device_count().unwrap_or(0);
            for index in 0..count {
                if let Some(gpu) = nvml_snapshot(nvml, index, worker_pid) {
                    out.push(gpu);
                }
            }
        }

        out.extend(sysfs_snapshots());
        out
    }
}

fn nvml_snapshot(nvml: &Nvml, index: u32, worker_pid: Option<u32>) -> Option<GpuSnapshot> {
    let device = nvml.device_by_index(index).ok()?;
    let name = device.name().ok()?;
    let memory = device.memory_info().ok()?;
    Some(GpuSnapshot {
        index: 0,
        name,
        vendor: "NVIDIA".into(),
        is_unified: false,
        vram_total: memory.total,
        vram_used: memory.used,
        vram_worker_used: worker_pid.and_then(|pid| nvml_worker_used(&device, pid)),
        shared_total: 0,
        shared_used: 0,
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
            if let UsedGpuMemory::Used(bytes) = process.used_gpu_memory {
                used = Some(used.map_or(bytes, |current| current.max(bytes)));
            }
        }
    }
    used
}

/// AMD/Intel GPUs exposed through DRM sysfs. NVIDIA cards are skipped because NVML
/// already provides richer data and avoids double-counting the same physical GPU.
fn sysfs_snapshots() -> Vec<GpuSnapshot> {
    let mut cards: Vec<PathBuf> = match fs::read_dir(DRM_ROOT) {
        Ok(entries) => entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| is_card_dir(path))
            .collect(),
        Err(_) => return Vec::new(),
    };
    cards.sort();

    let mut out = Vec::new();
    for card in cards {
        let device = card.join("device");
        let vendor_id = read_u64(&device.join("vendor")).unwrap_or(0) as u32;
        // 0x10DE is NVIDIA (handled via NVML); 0 is a virtual/non-PCI card.
        if vendor_id == 0 || vendor_id == 0x10DE {
            continue;
        }
        let vendor = vendor_name(vendor_id);

        let mut vram_total = read_u64(&device.join("mem_info_vram_total")).unwrap_or(0);
        let mut vram_used = read_u64(&device.join("mem_info_vram_used")).unwrap_or(0);
        if vram_total == 0 {
            // Best-effort fallback for newer discrete Intel drivers.
            vram_total = read_u64(&device.join("lmem_total_bytes")).unwrap_or(0);
            vram_used = read_u64(&device.join("lmem_used_bytes")).unwrap_or(0);
        }
        let shared_total = read_u64(&device.join("mem_info_gtt_total")).unwrap_or(0);
        let shared_used = read_u64(&device.join("mem_info_gtt_used")).unwrap_or(0);
        if vram_total == 0 && shared_total == 0 {
            continue;
        }

        let card_name = card
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "card".into());
        let driver = read_driver(&device);
        let name = match driver {
            Some(driver) => format!("{vendor} GPU ({driver}, {card_name})"),
            None => format!("{vendor} GPU ({card_name})"),
        };
        let util_pct = read_u64(&device.join("gpu_busy_percent")).map(|v| v.min(100) as u32);

        out.push(GpuSnapshot {
            index: 0,
            name,
            vendor: vendor.to_owned(),
            is_unified: looks_like_unified(vendor, vram_total, shared_total),
            vram_total,
            vram_used,
            vram_worker_used: None,
            shared_total,
            shared_used,
            util_pct,
            temp_c: None,
            power_w: None,
        });
    }
    out
}

fn is_card_dir(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let Some(rest) = name.strip_prefix("card") else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn read_driver(device: &Path) -> Option<String> {
    let text = fs::read_to_string(device.join("uevent")).ok()?;
    text.lines()
        .find_map(|line| line.strip_prefix("DRIVER=").map(str::to_owned))
}

fn read_u64(path: &Path) -> Option<u64> {
    let value = fs::read_to_string(path).ok()?;
    let value = value.trim();
    if let Some(hex) = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        value.parse().ok()
    }
}
