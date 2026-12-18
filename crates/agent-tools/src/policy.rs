//! Tool policies, sandbox configuration, output truncation and safe environment filtering.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    Off,
    Ask,
    Auto,
}

impl ApprovalMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Выкл",
            Self::Ask => "Спрашивать",
            Self::Auto => "Авто",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRisk {
    ReadOnly,
    WorkspaceWrite,
    Exec,
    McpExternal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSettings {
    pub agent_enabled: bool,
    pub fs_read_mode: ApprovalMode,
    pub fs_write_mode: ApprovalMode,
    pub shell_mode: ApprovalMode,
    pub python_mode: ApprovalMode,
    pub workspace_root: String,
    pub scratch_dir: String,
    pub timeout_secs: u64,
    pub memory_limit_mib: u64,
    pub max_output_bytes: usize,
    pub allow_network: bool,
    pub shell_path: String,
    pub python_path: String,
    pub max_steps: usize,
    pub compact_threshold_pct: u8,
    pub inline_attach_max_bytes: usize,
}

impl Default for ToolSettings {
    fn default() -> Self {
        let workspace = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".into());
        Self {
            agent_enabled: true,
            fs_read_mode: ApprovalMode::Auto,
            fs_write_mode: ApprovalMode::Ask,
            shell_mode: ApprovalMode::Ask,
            python_mode: ApprovalMode::Ask,
            workspace_root: workspace,
            scratch_dir: String::new(),
            timeout_secs: 30,
            memory_limit_mib: 1024,
            max_output_bytes: 12 * 1024,
            allow_network: false,
            shell_path: String::new(),
            python_path: String::new(),
            max_steps: 12,
            compact_threshold_pct: 75,
            inline_attach_max_bytes: 8 * 1024,
        }
    }
}

impl ToolSettings {
    pub fn effective_workspace(&self) -> PathBuf {
        let trimmed = self.workspace_root.trim();
        if trimmed.is_empty() {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
        } else {
            PathBuf::from(trimmed)
        }
    }

    pub fn effective_scratch(&self) -> PathBuf {
        let trimmed = self.scratch_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
        std::env::temp_dir().join("nyarness-agent-scratch")
    }

    pub fn mode_for_builtin(&self, name: &str) -> ApprovalMode {
        if !self.agent_enabled {
            return ApprovalMode::Off;
        }
        match name {
            "list_files" | "read_file" | "grep_files" | "load_skill" => self.fs_read_mode,
            "write_file" | "edit_file" => self.fs_write_mode,
            "run_shell" => self.shell_mode,
            "run_python" => self.python_mode,
            _ => ApprovalMode::Off,
        }
    }

    pub fn risk_for_builtin(name: &str) -> ToolRisk {
        match name {
            "list_files" | "read_file" | "grep_files" | "load_skill" => ToolRisk::ReadOnly,
            "write_file" | "edit_file" => ToolRisk::WorkspaceWrite,
            "run_shell" | "run_python" => ToolRisk::Exec,
            _ => ToolRisk::McpExternal,
        }
    }
}

/// Truncates `text` to at most `max_bytes` while staying on valid UTF-8 boundaries,
/// preserving both head and tail so errors at the bottom of command logs stay visible.
pub fn truncate_output(text: &str, max_bytes: usize, artifact_hint: Option<&str>) -> String {
    if max_bytes == 0 || text.len() <= max_bytes {
        return text.to_owned();
    }
    let head_budget = (max_bytes * 6) / 10;
    let tail_budget = max_bytes.saturating_sub(head_budget);
    let head_end = floor_char_boundary(text, head_budget);
    let tail_start = ceil_char_boundary(text, text.len().saturating_sub(tail_budget));
    let omitted = tail_start.saturating_sub(head_end);
    let hint = match artifact_hint {
        Some(path) => format!(" (full output saved to {path}; inspect with read_file)"),
        None => String::new(),
    };
    format!(
        "{}\n\n... [truncated {omitted} bytes{hint}] ...\n\n{}",
        &text[..head_end],
        &text[tail_start..]
    )
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Returns a sanitized environment allowlist for sandboxed child processes so API keys
/// and authentication tokens from the host process are never leaked.
pub fn clean_env(extra: &[(String, String)]) -> Vec<(String, String)> {
    const ALLOW: &[&str] = &[
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "LANG",
        "LC_ALL",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "TERM",
    ];
    let mut out = Vec::new();
    for (key, value) in std::env::vars() {
        let upper = key.to_ascii_uppercase();
        if is_secret_name(&upper) {
            continue;
        }
        if ALLOW.iter().any(|allowed| *allowed == upper) {
            out.push((key, value));
        }
    }
    out.push(("PYTHONUTF8".into(), "1".into()));
    out.push(("PYTHONIOENCODING".into(), "utf-8".into()));
    for (key, value) in extra {
        if !is_secret_name(&key.to_ascii_uppercase()) {
            out.push((key.clone(), value.clone()));
        }
    }
    out
}

fn is_secret_name(upper: &str) -> bool {
    upper.contains("API_KEY")
        || upper.contains("SECRET")
        || upper.contains("PASSWORD")
        || upper.contains("TOKEN")
        || upper.contains("CREDENTIAL")
        || upper.contains("COOKIE")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_output_keeps_head_and_tail_on_utf8_boundaries() {
        let text = format!("{}{}", "привет ".repeat(200), "КОНЕЦ_ЛОГА");
        let truncated = truncate_output(&text, 120, Some("scratch/step_1.log"));
        assert!(truncated.contains("привет"));
        assert!(truncated.contains("КОНЕЦ_ЛОГА"));
        assert!(truncated.contains("scratch/step_1.log"));
        assert!(truncated.contains("truncated"));
    }

    #[test]
    fn clean_env_strips_secrets() {
        assert!(is_secret_name("OPENAI_API_KEY"));
        assert!(is_secret_name("GITHUB_TOKEN"));
        assert!(is_secret_name("DB_PASSWORD"));
        assert!(!is_secret_name("PATH"));
        let env = clean_env(&[
            ("MY_API_KEY".into(), "leak".into()),
            ("SAFE_VAR".into(), "ok".into()),
        ]);
        assert!(!env.iter().any(|(k, _)| k == "MY_API_KEY"));
        assert!(env.iter().any(|(k, v)| k == "SAFE_VAR" && v == "ok"));
    }
}
