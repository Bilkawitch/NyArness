//! Parsers for `llama-server` stderr memory/offload logs and `--list-devices` output.

use core_ipc::{ActualPlacement, DeviceMemoryBreakdown, DeviceSpec};
use std::collections::BTreeMap;

const MIB: f64 = 1024.0 * 1024.0;

#[derive(Debug, Default)]
pub struct LogParser {
    offloaded_layers: Option<u32>,
    total_layers: Option<u32>,
    devices: BTreeMap<String, DeviceMemoryBreakdown>,
    saw_model_buffer: bool,
    pub model_loaded: bool,
    pub listening: bool,
    last_errors: Vec<String>,
}

impl LogParser {
    pub fn feed_line(&mut self, raw: &str) -> Option<(f32, &'static str)> {
        let line = raw.trim();
        if line.is_empty() {
            return None;
        }
        let lower = line.to_ascii_lowercase();

        if is_error_line(line, &lower) {
            self.last_errors.push(line.chars().take(240).collect());
            if self.last_errors.len() > 8 {
                self.last_errors.remove(0);
            }
        }

        if let Some(progress) = parse_status_change_progress(line) {
            return Some((0.15 + progress.clamp(0.0, 1.0) * 0.7, "loading tensors"));
        }

        if let Some((offloaded, total)) = parse_offloaded_layers(line) {
            self.offloaded_layers = Some(offloaded);
            self.total_layers = Some(total);
            return Some((0.55, "allocating tensors"));
        }

        if let Some((raw_dev, kind, mib)) = parse_buffer_size(line) {
            let dev_id = normalize_device_id(raw_dev);
            let bytes = (mib * MIB).round().max(0.0) as u64;
            let entry =
                self.devices
                    .entry(dev_id.clone())
                    .or_insert_with(|| DeviceMemoryBreakdown {
                        device_id: dev_id,
                        ..DeviceMemoryBreakdown::default()
                    });
            match kind {
                BufferKind::Model => {
                    entry.model_bytes = entry.model_bytes.saturating_add(bytes);
                    self.saw_model_buffer = true;
                    return Some((0.6, "loading tensors"));
                }
                BufferKind::Kv => {
                    entry.kv_bytes = entry.kv_bytes.saturating_add(bytes);
                    return Some((0.75, "initializing kv cache"));
                }
                BufferKind::Compute => {
                    entry.compute_bytes = entry.compute_bytes.saturating_add(bytes);
                    return Some((0.88, "reserving compute buffers"));
                }
                BufferKind::Output | BufferKind::Recurrent => {
                    entry.other_bytes = entry.other_bytes.saturating_add(bytes);
                    return Some((0.7, "allocating auxiliary buffers"));
                }
            }
        }

        if lower.contains("model loaded") {
            self.model_loaded = true;
            return Some((0.95, "warming up"));
        }
        if lower.contains("listening on http://") || lower.contains("http server listening") {
            self.listening = true;
            return Some((1.0, "ready"));
        }
        if lower.contains("loading model") {
            return Some((0.2, "reading gguf"));
        }
        None
    }

    pub fn build_placement(&self) -> ActualPlacement {
        let exact = self.offloaded_layers.is_some() && self.saw_model_buffer;
        let mut devices: Vec<DeviceMemoryBreakdown> = self.devices.values().cloned().collect();
        // Keep GPU devices first and CPU last for clean display.
        devices.sort_by_key(|d| d.device_id.eq_ignore_ascii_case("CPU"));
        ActualPlacement {
            offloaded_layers: self.offloaded_layers.unwrap_or(0),
            total_layers: self.total_layers.unwrap_or(0),
            devices,
            exact_from_backend: exact,
        }
    }

    pub fn error_summary(&self) -> String {
        if self.last_errors.is_empty() {
            return "llama-server exited before becoming ready".into();
        }
        // Prefer specific root-cause errors over the generic final shutdown line.
        let specific: Vec<&str> = self
            .last_errors
            .iter()
            .map(String::as_str)
            .filter(|line| {
                !line
                    .to_ascii_lowercase()
                    .contains("exiting due to model loading error")
            })
            .collect();
        if !specific.is_empty() {
            specific[0].to_owned()
        } else {
            self.last_errors.join(" | ")
        }
    }
}

fn is_error_line(line: &str, lower: &str) -> bool {
    line.contains(" E ")
        || lower.contains("error")
        || lower.contains("failed to ")
        || lower.contains("out of memory")
        || lower.contains("requires flash_attn")
}

fn parse_status_change_progress(line: &str) -> Option<f32> {
    if !line.contains("\"status_change\"") || !line.contains("\"value\":") {
        return None;
    }
    let idx = line.find("\"value\":")?;
    let rest = &line[idx + "\"value\":".len()..];
    let end = rest
        .find(|ch: char| !ch.is_ascii_digit() && ch != '.' && ch != '-')
        .unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok().filter(|v| v.is_finite())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BufferKind {
    Model,
    Kv,
    Compute,
    Output,
    Recurrent,
}

fn normalize_device_id(raw: &str) -> String {
    let upper = raw.trim().to_ascii_uppercase();
    if upper.starts_with("CPU") || upper.ends_with("_HOST") || upper == "BLAS" {
        "CPU".into()
    } else {
        raw.trim().to_owned()
    }
}

fn parse_offloaded_layers(line: &str) -> Option<(u32, u32)> {
    let idx = line.find("offloaded ")?;
    let rest = &line[idx + "offloaded ".len()..];
    let ratio = rest.split_whitespace().next()?;
    let (off, total) = ratio.split_once('/')?;
    Some((off.parse().ok()?, total.parse().ok()?))
}

fn parse_buffer_size(line: &str) -> Option<(&str, BufferKind, f64)> {
    let (marker, kind) = if line.contains(" model buffer size =") {
        (" model buffer size =", BufferKind::Model)
    } else if line.contains(" KV buffer size =") {
        (" KV buffer size =", BufferKind::Kv)
    } else if line.contains(" RS buffer size =") {
        (" RS buffer size =", BufferKind::Recurrent)
    } else if line.contains(" compute buffer size =") {
        (" compute buffer size =", BufferKind::Compute)
    } else if line.contains(" output buffer size =") {
        (" output buffer size =", BufferKind::Output)
    } else {
        return None;
    };

    let (before, after) = line.split_once(marker)?;
    let raw_dev = before.split_whitespace().last()?;
    let mib_str = after.split_whitespace().next()?;
    let mib: f64 = mib_str.parse().ok()?;
    if !mib.is_finite() {
        return None;
    }
    Some((raw_dev, kind, mib))
}

/// Parses `llama-server --list-devices` lines such as:
/// `  CUDA0: NVIDIA GeForce RTX 3050 Laptop GPU (4095 MiB, 3308 MiB free)`
pub fn parse_list_devices(output: &str) -> Vec<DeviceSpec> {
    let mut devices = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        let Some((id, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let id = id.trim();
        if id.is_empty()
            || id.eq_ignore_ascii_case("Available devices")
            || id.contains(' ')
            || rest.trim().is_empty()
        {
            continue;
        }
        let rest = rest.trim();
        let (name, vram_mib) = if let Some((n, parens)) = rest.rsplit_once('(') {
            let mib = parens
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            (n.trim().to_owned(), mib)
        } else {
            (rest.to_owned(), 0)
        };
        let is_unified = name.to_ascii_lowercase().contains("integrated")
            || id.to_ascii_uppercase().starts_with("METAL");
        devices.push(DeviceSpec {
            id: id.to_owned(),
            name,
            vram_total: vram_mib.saturating_mul(1024 * 1024),
            is_unified,
        });
    }
    devices.push(DeviceSpec {
        id: "CPU".into(),
        name: "Host CPU".into(),
        vram_total: 0,
        is_unified: false,
    });
    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_llama_b13051_stderr_logs() {
        let lines = [
            "0.01.030.716 I load_tensors: offloaded 12/25 layers to GPU",
            "0.01.030.724 I load_tensors:   CPU_Mapped model buffer size =   138.93 MiB",
            "0.01.030.726 I load_tensors:   CPU_Mapped model buffer size =     9.27 MiB",
            "0.01.030.727 I load_tensors:   CPU_Mapped model buffer size =    70.43 MiB",
            "0.01.030.729 I load_tensors:        CUDA0 model buffer size =   244.35 MiB",
            "0.01.158.565 I llama_context:  CUDA_Host  output buffer size =     0.58 MiB",
            "0.01.161.334 I llama_kv_cache:        CPU KV buffer size =    13.00 MiB",
            "0.01.162.426 I llama_kv_cache:      CUDA0 KV buffer size =    11.00 MiB",
            "0.01.444.842 I sched_reserve:      CUDA0 compute buffer size =    41.00 MiB",
            "0.01.444.844 I sched_reserve:  CUDA_Host compute buffer size =     9.02 MiB",
            "0.01.662.259 I srv  server_run_i: model loaded",
            "0.01.663.333 I srv  server_on_li: listening on http://127.0.0.1:18931",
        ];

        let mut parser = LogParser::default();
        for line in lines {
            parser.feed_line(line);
        }

        assert!(parser.model_loaded);
        assert!(parser.listening);
        let placement = parser.build_placement();
        assert!(placement.exact_from_backend);
        assert_eq!(placement.offloaded_layers, 12);
        assert_eq!(placement.total_layers, 25);
        assert_eq!(placement.devices.len(), 2);

        let gpu = &placement.devices[0];
        let cpu = &placement.devices[1];
        assert_eq!(gpu.device_id, "CUDA0");
        assert_eq!(cpu.device_id, "CPU");
        assert!((gpu.model_bytes as f64 / MIB - 244.35).abs() < 0.01);
        assert!((cpu.model_bytes as f64 / MIB - (138.93 + 9.27 + 70.43)).abs() < 0.01);
        assert!((gpu.kv_bytes as f64 / MIB - 11.0).abs() < 0.01);
        assert!((cpu.kv_bytes as f64 / MIB - 13.0).abs() < 0.01);
        assert!((gpu.compute_bytes as f64 / MIB - 41.0).abs() < 0.01);
        assert!((cpu.compute_bytes as f64 / MIB - 9.02).abs() < 0.01);
        assert!((cpu.other_bytes as f64 / MIB - 0.58).abs() < 0.01);
    }

    #[test]
    fn parses_list_devices_output() {
        let sample = "\
Available devices:
  CUDA0: NVIDIA GeForce RTX 3050 Laptop GPU (4095 MiB, 3308 MiB free)
";
        let devices = parse_list_devices(sample);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].id, "CUDA0");
        assert_eq!(devices[0].vram_total, 4095 * 1024 * 1024);
        assert!(!devices[0].is_unified);
        assert_eq!(devices[1].id, "CPU");
    }

    #[test]
    fn surfaces_root_cause_error_and_parses_recurrent_state_buffer() {
        let mut parser = LogParser::default();
        parser.feed_line(
            "0.01.775.668 I llama_memory_recurrent:        CPU RS buffer size =    19.27 MiB",
        );
        parser.feed_line(
            "0.05.959.271 E llama_init_from_model: quantized V cache requires flash_attn to be enabled",
        );
        parser.feed_line("0.05.962.032 E srv  server_run_i: exiting due to model loading error");
        let placement = parser.build_placement();
        assert_eq!(placement.devices.len(), 1);
        assert!((placement.devices[0].other_bytes as f64 / MIB - 19.27).abs() < 0.01);
        assert!(
            parser
                .error_summary()
                .contains("quantized V cache requires flash_attn")
        );
    }
}
