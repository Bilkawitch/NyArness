#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod fallback;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod nvml_common;
#[cfg(target_os = "windows")]
mod windows;

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub(crate) use fallback::Platform;
#[cfg(target_os = "linux")]
pub(crate) use linux::Platform;
#[cfg(target_os = "windows")]
pub(crate) use windows::Platform;

pub(crate) const MIB: u64 = 1024 * 1024;

/// Map PCI vendor ids (as reported by DXGI and Linux sysfs) to display names.
#[allow(dead_code)]
pub(crate) fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        _ => "Unknown",
    }
}

/// Heuristic for integrated GPUs that mostly live in shared system memory.
///
/// On Windows an iGPU typically reports ~128-512 MiB of dedicated VRAM and a large
/// `SharedSystemMemory`; on Linux APUs the same role is played by a large GTT. Discrete
/// cards report most of their memory as dedicated, so they stay non-unified.
#[allow(dead_code)]
pub(crate) fn looks_like_unified(vendor: &str, dedicated_vram: u64, shared_total: u64) -> bool {
    let integrated_vendor = matches!(vendor, "Intel" | "AMD" | "Qualcomm" | "Apple");
    integrated_vendor
        && dedicated_vram <= 512 * MIB
        && shared_total >= 256 * MIB
        && shared_total >= dedicated_vram.saturating_mul(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendor_ids_map_to_names() {
        assert_eq!(vendor_name(0x10DE), "NVIDIA");
        assert_eq!(vendor_name(0x1002), "AMD");
        assert_eq!(vendor_name(0x8086), "Intel");
        assert_eq!(vendor_name(0x106B), "Apple");
        assert_eq!(vendor_name(0x5143), "Qualcomm");
        assert_eq!(vendor_name(0x1234), "Unknown");
    }

    #[test]
    fn unified_heuristic_does_not_merge_discrete_gpus() {
        // Intel/AMD iGPU: small dedicated carve-out plus a large shared pool.
        assert!(looks_like_unified("Intel", 128 * MIB, 8 * 1024 * MIB));
        assert!(looks_like_unified("AMD", 512 * MIB, 16 * 1024 * MIB));
        // Discrete cards keep their weights in dedicated VRAM.
        assert!(!looks_like_unified("AMD", 8 * 1024 * MIB, 16 * 1024 * MIB));
        assert!(!looks_like_unified("NVIDIA", 128 * MIB, 8 * 1024 * MIB));
        // No meaningful shared pool => not unified.
        assert!(!looks_like_unified("Intel", 128 * MIB, 128 * MIB));
        assert!(!looks_like_unified("Unknown", 0, 8 * 1024 * MIB));
    }
}
