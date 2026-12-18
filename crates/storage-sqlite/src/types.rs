use core_ipc::{LoadConfig, SamplingParams};
use rusqlite::types::{FromSql, FromSqlError, FromSqlResult, ValueRef};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

/// Current Unix time in seconds, matching the `*_at` columns in SQLite.
pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    System,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::System => "system",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "system" => Ok(Self::System),
            other => Err(format!("unknown message role: {other}")),
        }
    }
}

impl FromSql for Role {
    fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
        let text = value.as_str()?;
        text.parse::<Self>().map_err(|message| {
            FromSqlError::Other(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                message,
            )))
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
    pub system_prompt: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: i64,
    pub conversation_id: i64,
    pub parent_id: Option<i64>,
    pub role: Role,
    pub content: String,
    pub model_name: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub eval_tokens: Option<u32>,
    pub eval_tps: Option<f64>,
    pub created_at: i64,
}

/// Insert payload for a message. Use [`NewMessage::new`] and tweak public fields as needed.
#[derive(Debug, Clone, PartialEq)]
pub struct NewMessage {
    pub conversation_id: i64,
    pub parent_id: Option<i64>,
    pub role: Role,
    pub content: String,
    pub model_name: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub eval_tokens: Option<u32>,
    pub eval_tps: Option<f64>,
    pub created_at: i64,
}

impl NewMessage {
    pub fn new(
        conversation_id: i64,
        parent_id: Option<i64>,
        role: Role,
        content: impl Into<String>,
    ) -> Self {
        Self {
            conversation_id,
            parent_id,
            role,
            content: content.into(),
            model_name: None,
            prompt_tokens: None,
            eval_tokens: None,
            eval_tps: None,
            created_at: now_unix(),
        }
    }

    /// Attach generation stats reported by `WorkerEvent::GenerationStats`.
    pub fn with_stats(
        mut self,
        model_name: impl Into<String>,
        prompt_tokens: u32,
        eval_tokens: u32,
        eval_tps: f64,
    ) -> Self {
        self.model_name = Some(model_name.into());
        self.prompt_tokens = Some(prompt_tokens);
        self.eval_tokens = Some(eval_tokens);
        self.eval_tps = Some(eval_tps);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub message: Message,
    /// FTS5 snippet with matches wrapped in `[...]`.
    pub snippet: String,
    /// SQLite `bm25()` score (more negative is a better match).
    pub rank: f64,
}

/// Launch preset keyed by model content fingerprint, not by file path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPreset {
    pub model_fingerprint: String,
    pub display_name: String,
    pub last_path: String,
    pub load_config: LoadConfig,
    pub sampling: SamplingParams,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCalibration {
    pub id: i64,
    pub model_fingerprint: String,
    pub backend: String,
    pub gpu_name: String,
    pub n_ctx: u32,
    pub n_gpu_layers: i32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub overrides_hash: String,
    pub predicted_vram_bytes: u64,
    pub actual_vram_bytes: u64,
    pub predicted_ram_bytes: u64,
    pub actual_ram_bytes: u64,
    pub compute_vram_bytes: u64,
    pub measured_at: i64,
}

/// Insert payload for a measured load. `id` is assigned by SQLite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewMemoryCalibration {
    pub model_fingerprint: String,
    pub backend: String,
    pub gpu_name: String,
    pub n_ctx: u32,
    pub n_gpu_layers: i32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub overrides_hash: String,
    pub predicted_vram_bytes: u64,
    pub actual_vram_bytes: u64,
    pub predicted_ram_bytes: u64,
    pub actual_ram_bytes: u64,
    pub compute_vram_bytes: u64,
    pub measured_at: i64,
}

/// Exact-match lookup key used to find the latest calibration for a planned load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationQuery {
    pub model_fingerprint: String,
    pub backend: String,
    pub gpu_name: String,
    pub n_ctx: u32,
    pub n_gpu_layers: i32,
    pub kv_type_k: String,
    pub kv_type_v: String,
    pub overrides_hash: String,
}

impl From<&NewMemoryCalibration> for CalibrationQuery {
    fn from(value: &NewMemoryCalibration) -> Self {
        Self {
            model_fingerprint: value.model_fingerprint.clone(),
            backend: value.backend.clone(),
            gpu_name: value.gpu_name.clone(),
            n_ctx: value.n_ctx,
            n_gpu_layers: value.n_gpu_layers,
            kv_type_k: value.kv_type_k.clone(),
            kv_type_v: value.kv_type_v.clone(),
            overrides_hash: value.overrides_hash.clone(),
        }
    }
}
