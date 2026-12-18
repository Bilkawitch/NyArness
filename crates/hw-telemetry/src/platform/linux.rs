use super::nvml_common::nvml_snapshot;
use super::{looks_like_unified, vendor_name};
use crate::types::GpuSnapshot;
use nvml_wrapper::Nvml;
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
        let device_id = read_u64(&device.join("device")).map(|id| id as u32);

        let (vram_total, vram_used) = match read_u64(&device.join("mem_info_vram_total")) {
            Some(total) if total > 0 => (total, read_u64(&device.join("mem_info_vram_used"))),
            _ => {
                // Best-effort fallback for newer discrete Intel drivers.
                let total = read_u64(&device.join("lmem_total_bytes")).unwrap_or(0);
                let used = read_u64(&device.join("lmem_used_bytes"));
                (total, used)
            }
        };
        let shared_total = read_u64(&device.join("mem_info_gtt_total")).unwrap_or(0);
        let shared_used = read_u64(&device.join("mem_info_gtt_used"));
        if vram_total == 0 && shared_total == 0 {
            continue;
        }

        let driver = read_driver(&device);
        let name = format_sysfs_gpu_name(vendor, driver.as_deref(), vendor_id, device_id);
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

/// Uses stable PCI identifiers instead of volatile DRM `cardN` numbering so
/// `memory_calibrations` keyed by `gpu_name` remain valid across card reordering.
fn format_sysfs_gpu_name(
    vendor: &str,
    driver: Option<&str>,
    vendor_id: u32,
    device_id: Option<u32>,
) -> String {
    match (driver, device_id) {
        (Some(driver), Some(dev)) => format!("{vendor} GPU ({driver}, {vendor_id:04x}:{dev:04x})"),
        (Some(driver), None) => format!("{vendor} GPU ({driver})"),
        (None, Some(dev)) => format!("{vendor} GPU ({vendor_id:04x}:{dev:04x})"),
        (None, None) => format!("{vendor} GPU"),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysfs_name_avoids_unstable_card_index() {
        assert_eq!(
            format_sysfs_gpu_name("AMD", Some("amdgpu"), 0x1002, Some(0x744c)),
            "AMD GPU (amdgpu, 1002:744c)"
        );
        assert_eq!(
            format_sysfs_gpu_name("Intel", None, 0x8086, Some(0x56a0)),
            "Intel GPU (8086:56a0)"
        );
        assert_eq!(
            format_sysfs_gpu_name("Intel", Some("i915"), 0x8086, None),
            "Intel GPU (i915)"
        );
    }
}
