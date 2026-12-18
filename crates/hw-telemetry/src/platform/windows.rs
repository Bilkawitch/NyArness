use super::nvml_common::{
    NvmlDeviceInfo, PciAddress, nvml_device_info, nvml_sample, nvml_snapshot,
};
use super::{looks_like_unified, vendor_name};
use crate::types::GpuSnapshot;
use nvml_wrapper::Nvml;
use std::collections::HashMap;
use std::ffi::c_void;
use windows::Wdk::Graphics::Direct3D::{
    D3DKMT_ADAPTERADDRESS, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID,
    D3DKMT_QUERYADAPTERINFO, D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
    KMTQAITYPE_ADAPTERADDRESS,
};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};
use windows::Win32::System::Performance::{
    PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE,
    PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA, PdhAddEnglishCounterW, PdhCloseQuery,
    PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
};
use windows::core::w;

type LuidKey = (i32, u32);

pub(crate) struct Platform {
    nvml: Option<Nvml>,
    pdh: Option<PdhGpuMemory>,
}

struct DxgiAdapterSample {
    name: String,
    vendor: String,
    luid: LuidKey,
    pci: Option<PciAddress>,
    is_unified: bool,
    vram_total: u64,
    shared_total: u64,
}

#[derive(Default)]
struct SystemGpuMem {
    dedicated_used: Option<u64>,
    shared_used: Option<u64>,
}

/// System-wide per-adapter GPU memory counters via PDH.
///
/// Unlike `IDXGIAdapter3::QueryVideoMemoryInfo` (which only reports the current GUI
/// process's own usage), `\GPU Adapter Memory(*)\Dedicated Usage` and `Shared Usage`
/// report system-wide allocations keyed by adapter LUID.
struct PdhGpuMemory {
    query: PDH_HQUERY,
    dedicated: PDH_HCOUNTER,
    shared: PDH_HCOUNTER,
}

impl PdhGpuMemory {
    fn new() -> Option<Self> {
        let mut query = PDH_HQUERY::default();
        // SAFETY: `query` is a valid out-pointer.
        if unsafe { PdhOpenQueryW(None, 0, &mut query) } != 0 {
            return None;
        }
        let mut dedicated = PDH_HCOUNTER::default();
        let mut shared = PDH_HCOUNTER::default();
        // English counter paths work regardless of Windows UI locale.
        let ded_ok = unsafe {
            PdhAddEnglishCounterW(
                query,
                w!(r"\GPU Adapter Memory(*)\Dedicated Usage"),
                0,
                &mut dedicated,
            )
        } == 0;
        let shr_ok = unsafe {
            PdhAddEnglishCounterW(
                query,
                w!(r"\GPU Adapter Memory(*)\Shared Usage"),
                0,
                &mut shared,
            )
        } == 0;
        if !ded_ok && !shr_ok {
            unsafe {
                let _ = PdhCloseQuery(query);
            }
            return None;
        }
        Some(Self {
            query,
            dedicated,
            shared,
        })
    }

    fn sample(&mut self) -> HashMap<LuidKey, SystemGpuMem> {
        let mut out: HashMap<LuidKey, SystemGpuMem> = HashMap::new();
        // SAFETY: `self.query` is a live query handle created by `PdhOpenQueryW`.
        if unsafe { PdhCollectQueryData(self.query) } != 0 {
            return out;
        }
        if !self.dedicated.0.is_null() {
            for (luid, bytes) in read_pdh_counter_by_luid(self.dedicated) {
                let entry = out.entry(luid).or_default();
                entry.dedicated_used =
                    Some(entry.dedicated_used.unwrap_or(0).saturating_add(bytes));
            }
        }
        if !self.shared.0.is_null() {
            for (luid, bytes) in read_pdh_counter_by_luid(self.shared) {
                let entry = out.entry(luid).or_default();
                entry.shared_used = Some(entry.shared_used.unwrap_or(0).saturating_add(bytes));
            }
        }
        out
    }
}

impl Drop for PdhGpuMemory {
    fn drop(&mut self) {
        if !self.query.0.is_null() {
            unsafe {
                let _ = PdhCloseQuery(self.query);
            }
        }
    }
}

fn read_pdh_counter_by_luid(counter: PDH_HCOUNTER) -> Vec<(LuidKey, u64)> {
    let mut buf_size = 0u32;
    let mut item_count = 0u32;
    let status = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut buf_size, &mut item_count, None)
    };
    if status != PDH_MORE_DATA || buf_size == 0 {
        return Vec::new();
    }

    // Use `u64` backing storage so the item array is always 8-byte aligned.
    let mut raw = vec![0u64; (buf_size as usize).div_ceil(std::mem::size_of::<u64>())];
    let status = unsafe {
        PdhGetFormattedCounterArrayW(
            counter,
            PDH_FMT_LARGE,
            &mut buf_size,
            &mut item_count,
            Some(raw.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W),
        )
    };
    if status != 0 {
        return Vec::new();
    }

    let items = unsafe {
        std::slice::from_raw_parts(
            raw.as_ptr() as *const PDH_FMT_COUNTERVALUE_ITEM_W,
            item_count as usize,
        )
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let cstatus = item.FmtValue.CStatus;
        if cstatus != PDH_CSTATUS_VALID_DATA && cstatus != PDH_CSTATUS_NEW_DATA {
            continue;
        }
        // SAFETY: `szName` points into `raw` and is NUL-terminated by PDH.
        let name = unsafe { item.szName.to_string() }.unwrap_or_default();
        let Some(luid) = parse_pdh_luid(&name) else {
            continue;
        };
        // SAFETY: requested `PDH_FMT_LARGE`, so `largeValue` is the active union member.
        let value = unsafe { item.FmtValue.Anonymous.largeValue };
        if value >= 0 {
            out.push((luid, value as u64));
        }
    }
    out
}

fn parse_pdh_luid(instance_name: &str) -> Option<LuidKey> {
    let mut parts = instance_name.split('_');
    if !parts.next()?.eq_ignore_ascii_case("luid") {
        return None;
    }
    let high_str = parts.next()?;
    let low_str = parts.next()?;
    let high = u32::from_str_radix(
        high_str
            .strip_prefix("0x")
            .or_else(|| high_str.strip_prefix("0X"))
            .unwrap_or(high_str),
        16,
    )
    .ok()? as i32;
    let low = u32::from_str_radix(
        low_str
            .strip_prefix("0x")
            .or_else(|| low_str.strip_prefix("0X"))
            .unwrap_or(low_str),
        16,
    )
    .ok()?;
    Some((high, low))
}

impl Platform {
    pub(crate) fn new() -> Self {
        Self {
            // NVML is optional: non-NVIDIA machines simply fail to initialize it.
            nvml: Nvml::init().ok(),
            pdh: PdhGpuMemory::new(),
        }
    }

    pub(crate) fn sample(&mut self, worker_pid: Option<u32>) -> Vec<GpuSnapshot> {
        let adapters = enumerate_dxgi();
        let pdh_map = self
            .pdh
            .as_mut()
            .map(PdhGpuMemory::sample)
            .unwrap_or_default();
        let mut out = Vec::new();
        let Some(nvml) = self.nvml.as_ref() else {
            out.extend(adapters.into_iter().map(|adapter| {
                let mem = pdh_map.get(&adapter.luid);
                gpu_from_dxgi(adapter, mem)
            }));
            return out;
        };

        let nvml_infos = nvml_device_info(nvml);
        let nvidia_dxgi_count = adapters.iter().filter(|a| a.vendor == "NVIDIA").count();
        let mut used_nvml: Vec<usize> = Vec::new();

        for adapter in adapters {
            let luid = adapter.luid;
            let pci = adapter.pci;
            let mem = pdh_map.get(&luid);
            let mut gpu = gpu_from_dxgi(adapter, mem);
            if gpu.vendor == "NVIDIA"
                && let Some(index) =
                    pick_nvml_index(pci, &gpu.name, &nvml_infos, &used_nvml, nvidia_dxgi_count)
            {
                used_nvml.push(index);
                if let Some(sample) = nvml_sample(nvml, index as u32, worker_pid) {
                    gpu.name = sample.name;
                    gpu.is_unified = false;
                    gpu.vram_total = sample.total;
                    gpu.vram_used = Some(sample.used);
                    gpu.vram_worker_used = sample.worker_used;
                    gpu.util_pct = sample.util_pct;
                    gpu.temp_c = sample.temp_c;
                    gpu.power_w = sample.power_w;
                }
            }
            out.push(gpu);
        }

        // If DXGI did not enumerate an NVIDIA GPU (or failed entirely), keep NVML devices.
        for index in 0..nvml_infos.len() {
            if used_nvml.contains(&index) {
                continue;
            }
            if let Some(gpu) = nvml_snapshot(nvml, index as u32, worker_pid) {
                out.push(gpu);
            }
        }
        out
    }
}

fn pick_nvml_index(
    dxgi_pci: Option<PciAddress>,
    dxgi_name: &str,
    nvml_infos: &[NvmlDeviceInfo],
    used: &[usize],
    nvidia_dxgi_count: usize,
) -> Option<usize> {
    // 1. Prefer exact PCI bus/device/function matching (reliable on multi-GPU systems).
    if let Some(pci) = dxgi_pci
        && let Some((index, _)) = nvml_infos
            .iter()
            .enumerate()
            .find(|(i, info)| !used.contains(i) && info.pci == Some(pci))
    {
        return Some(index);
    }

    // 2. Fall back to normalized name matching (strips vendor prefix / "Laptop GPU" suffix).
    let norm_dxgi = normalize_gpu_name(dxgi_name);
    if !norm_dxgi.is_empty()
        && let Some((index, _)) = nvml_infos.iter().enumerate().find(|(i, info)| {
            !used.contains(i)
                && info
                    .name
                    .as_deref()
                    .is_some_and(|n| normalize_gpu_name(n) == norm_dxgi)
        })
    {
        return Some(index);
    }

    // 3. Only match positionally when there is a single NVIDIA card on both sides; never
    //    guess across multiple unmatched cards and risk swapping their telemetry.
    if nvidia_dxgi_count == 1 && nvml_infos.len() == 1 && !used.contains(&0) {
        return Some(0);
    }
    None
}

fn normalize_gpu_name(name: &str) -> String {
    let mut s = name.trim().to_ascii_lowercase();
    for prefix in ["nvidia ", "geforce "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_owned();
        }
    }
    if let Some(rest) = s.strip_suffix(" laptop gpu") {
        s = rest.to_owned();
    }
    s.trim().to_owned()
}

fn gpu_from_dxgi(adapter: DxgiAdapterSample, system_mem: Option<&SystemGpuMem>) -> GpuSnapshot {
    GpuSnapshot {
        index: 0,
        name: adapter.name,
        vendor: adapter.vendor,
        is_unified: adapter.is_unified,
        vram_total: adapter.vram_total,
        vram_used: system_mem.and_then(|m| m.dedicated_used),
        vram_worker_used: None,
        shared_total: adapter.shared_total,
        shared_used: system_mem.and_then(|m| m.shared_used),
        util_pct: None,
        temp_c: None,
        power_w: None,
    }
}

fn query_pci_address_from_luid(luid: LUID) -> Option<PciAddress> {
    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: luid,
        hAdapter: 0,
    };
    // SAFETY: `open` is a valid struct passed to GDI/D3DKMT.
    let status = unsafe { D3DKMTOpenAdapterFromLuid(&mut open) };
    if status.is_err() || open.hAdapter == 0 {
        return None;
    }

    let mut addr = D3DKMT_ADAPTERADDRESS::default();
    let mut info = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_ADAPTERADDRESS,
        pPrivateDriverData: (&mut addr as *mut D3DKMT_ADAPTERADDRESS).cast::<c_void>(),
        PrivateDriverDataSize: std::mem::size_of::<D3DKMT_ADAPTERADDRESS>() as u32,
    };
    let qstatus = unsafe { D3DKMTQueryAdapterInfo(&mut info) };
    let close = D3DKMT_CLOSEADAPTER {
        hAdapter: open.hAdapter,
    };
    unsafe {
        let _ = D3DKMTCloseAdapter(&close);
    }
    qstatus
        .is_ok()
        .then_some((addr.BusNumber, addr.DeviceNumber, addr.FunctionNumber))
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
        let luid = (desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);
        let pci = query_pci_address_from_luid(desc.AdapterLuid);

        out.push(DxgiAdapterSample {
            name,
            vendor,
            luid,
            pci,
            is_unified,
            vram_total,
            shared_total,
        });
    }
    out
}

fn utf16_name(raw: &[u16]) -> String {
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    String::from_utf16_lossy(&raw[..end]).trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pdh_gpu_adapter_luid() {
        assert_eq!(
            parse_pdh_luid("luid_0x00000000_0x00012a3b_phys_0"),
            Some((0, 0x0001_2a3b))
        );
        assert_eq!(
            parse_pdh_luid("LUID_0xFFFFFFFF_0x00000010_phys_1"),
            Some((-1, 0x10))
        );
        assert_eq!(parse_pdh_luid("total"), None);
        assert_eq!(parse_pdh_luid("luid_bad"), None);
    }

    #[test]
    fn nvml_matching_prefers_pci_and_avoids_guessing_on_multi_gpu() {
        let infos = vec![
            NvmlDeviceInfo {
                name: Some("NVIDIA GeForce RTX 4090".into()),
                pci: Some((1, 0, 0)),
            },
            NvmlDeviceInfo {
                name: Some("NVIDIA GeForce RTX 4090".into()),
                pci: Some((2, 0, 0)),
            },
        ];
        // Identical names disambiguated by PCI address.
        assert_eq!(
            pick_nvml_index(Some((2, 0, 0)), "NVIDIA GeForce RTX 4090", &infos, &[], 2),
            Some(1)
        );
        // Unmatched multi-GPU returns None instead of swapping cards.
        assert_eq!(
            pick_nvml_index(Some((9, 0, 0)), "Unknown RTX", &infos, &[], 2),
            None
        );
        // Single GPU allows suffix normalization / fallback.
        let single = vec![NvmlDeviceInfo {
            name: Some("RTX 4060 Laptop GPU".into()),
            pci: Some((1, 0, 0)),
        }];
        assert_eq!(
            pick_nvml_index(None, "NVIDIA GeForce RTX 4060", &single, &[], 1),
            Some(0)
        );
        assert_eq!(
            pick_nvml_index(None, "Other Name", &single, &[], 1),
            Some(0)
        );
    }
}
