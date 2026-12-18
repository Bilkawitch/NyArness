//! JSON-lines message types exchanged between the UI and a backend driver.
//!
//! All sizes are bytes. All durations are milliseconds unless the field name says otherwise.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceSpec {
    /// Stable backend device id, for example `"CUDA0"`, `"Vulkan0"` or `"CPU"`.
    pub id: String,
    pub name: String,
    /// Dedicated VRAM for discrete GPUs; `0` for CPU.
    pub vram_total: u64,
    /// `true` for APUs / Apple Silicon where the GPU shares system RAM.
    pub is_unified: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorOverride {
    /// Regex or prefix in llama.cpp `-ot` style, e.g. `blk\.[0-9]+\.ffn_.*_exps`.
    pub pattern: String,
    /// Target device id such as `"CPU"`, `"CUDA0"` or `"Vulkan0"`.
    pub device: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadConfig {
    pub model_path: String,
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_threads: u32,
    pub n_gpu_layers: i32,
    pub main_gpu: Option<u32>,
    pub tensor_split: Vec<f32>,
    /// KV cache key type: `"f16"`, `"q8_0"`, `"q4_0"`, ...
    pub kv_type_k: String,
    /// KV cache value type: `"f16"`, `"q8_0"`, `"q4_0"`, ...
    pub kv_type_v: String,
    pub flash_attn: bool,
    pub mmap: bool,
    pub tensor_overrides: Vec<TensorOverride>,
}

impl LoadConfig {
    /// Baseline config for a local llama.cpp worker. Tweak fields before sending.
    pub fn new(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            n_ctx: 4096,
            n_batch: 2048,
            n_ubatch: 512,
            n_threads: 4,
            n_gpu_layers: 0,
            main_gpu: None,
            tensor_split: Vec::new(),
            kv_type_k: "f16".into(),
            kv_type_v: "f16".into(),
            flash_attn: false,
            mmap: true,
            tensor_overrides: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DeviceMemoryBreakdown {
    /// Device id such as `"CUDA0"` or `"CPU"`.
    pub device_id: String,
    pub model_bytes: u64,
    pub kv_bytes: u64,
    pub compute_bytes: u64,
    pub other_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ActualPlacement {
    pub offloaded_layers: u32,
    pub total_layers: u32,
    pub devices: Vec<DeviceMemoryBreakdown>,
    /// `false` when the numbers are an estimate, a mock, or parsed from a fallback delta.
    pub exact_from_backend: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.1,
            seed: None,
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiCommand {
    Probe,
    LoadModel {
        req_id: u64,
        cfg: LoadConfig,
    },
    UnloadModel {
        req_id: u64,
    },
    Generate {
        req_id: u64,
        prompt: String,
        sampling: SamplingParams,
    },
    Cancel {
        req_id: u64,
    },
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    Capabilities {
        /// `"llama.cpp"`, `"prismllm"`, `"mock"`, `"openai"`, ...
        backend: String,
        version: String,
        devices: Vec<DeviceSpec>,
        supports_tensor_override: bool,
        supports_kv_quant: bool,
    },
    LoadProgress {
        req_id: u64,
        progress: f32,
        stage: String,
    },
    Loaded {
        req_id: u64,
        placement: ActualPlacement,
        load_ms: u64,
    },
    Unloaded {
        req_id: u64,
    },
    Token {
        req_id: u64,
        text: String,
    },
    GenerationStats {
        req_id: u64,
        prompt_tokens: u32,
        prompt_ms: f64,
        eval_tokens: u32,
        eval_ms: f64,
        kv_used_tokens: u32,
        /// `"stop"`, `"length"`, `"cancelled"`, `"eof"`, ...
        stop_reason: String,
    },
    Log {
        level: String,
        text: String,
    },
    Error {
        req_id: Option<u64>,
        code: String,
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_tags_are_snake_case() {
        let json = serde_json::to_value(UiCommand::Probe).unwrap();
        assert_eq!(json, serde_json::json!({ "type": "probe" }));

        let json = serde_json::to_value(UiCommand::Cancel { req_id: 7 }).unwrap();
        assert_eq!(json, serde_json::json!({ "type": "cancel", "req_id": 7 }));

        let json = serde_json::to_value(UiCommand::Shutdown).unwrap();
        assert_eq!(json, serde_json::json!({ "type": "shutdown" }));
    }

    #[test]
    fn commands_round_trip() {
        let commands = vec![
            UiCommand::Probe,
            UiCommand::LoadModel {
                req_id: 1,
                cfg: LoadConfig::new("C:/models/test.gguf"),
            },
            UiCommand::UnloadModel { req_id: 2 },
            UiCommand::Generate {
                req_id: 3,
                prompt: "hello".into(),
                sampling: SamplingParams::default(),
            },
            UiCommand::Cancel { req_id: 3 },
            UiCommand::Shutdown,
        ];
        for cmd in commands {
            let line = serde_json::to_string(&cmd).unwrap();
            assert!(!line.contains('\n'));
            let parsed: UiCommand = serde_json::from_str(&line).unwrap();
            assert_eq!(parsed, cmd);
        }
    }

    #[test]
    fn events_round_trip() {
        let events = vec![
            WorkerEvent::Capabilities {
                backend: "mock".into(),
                version: "0.1.0".into(),
                devices: vec![DeviceSpec {
                    id: "CPU".into(),
                    name: "Mock CPU".into(),
                    vram_total: 0,
                    is_unified: false,
                }],
                supports_tensor_override: true,
                supports_kv_quant: true,
            },
            WorkerEvent::LoadProgress {
                req_id: 1,
                progress: 0.5,
                stage: "kv cache".into(),
            },
            WorkerEvent::Loaded {
                req_id: 1,
                placement: ActualPlacement {
                    offloaded_layers: 20,
                    total_layers: 32,
                    devices: vec![DeviceMemoryBreakdown {
                        device_id: "CUDA0".into(),
                        model_bytes: 1024,
                        kv_bytes: 512,
                        compute_bytes: 256,
                        other_bytes: 0,
                    }],
                    exact_from_backend: true,
                },
                load_ms: 1234,
            },
            WorkerEvent::Unloaded { req_id: 2 },
            WorkerEvent::Token {
                req_id: 3,
                text: " hi".into(),
            },
            WorkerEvent::GenerationStats {
                req_id: 3,
                prompt_tokens: 5,
                prompt_ms: 12.5,
                eval_tokens: 1,
                eval_ms: 8.0,
                kv_used_tokens: 6,
                stop_reason: "stop".into(),
            },
            WorkerEvent::Log {
                level: "info".into(),
                text: "ready".into(),
            },
            WorkerEvent::Error {
                req_id: Some(3),
                code: "bad_request".into(),
                message: "missing prompt".into(),
            },
        ];
        for ev in events {
            let line = serde_json::to_string(&ev).unwrap();
            assert!(!line.contains('\n'));
            let parsed: WorkerEvent = serde_json::from_str(&line).unwrap();
            assert_eq!(parsed, ev);
        }
    }

    #[test]
    fn event_shape_matches_documented_wire_format() {
        let ev = WorkerEvent::Token {
            req_id: 9,
            text: "ok".into(),
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"token","req_id":9,"text":"ok"}"#
        );

        let ev = WorkerEvent::Error {
            req_id: None,
            code: "bad_json".into(),
            message: "expected value".into(),
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"error","req_id":null,"code":"bad_json","message":"expected value"}"#
        );
    }
}
