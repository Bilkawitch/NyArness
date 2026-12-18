//! Synchronous agent tools for NyArness (no `tokio`):
//! - ripgrep-backed workspace filesystem tools (`ignore`, `grep-searcher`, `grep-regex`)
//! - `agentskills.io` `SKILL.md` progressive-disclosure catalog (`yaml-rust2`)
//! - OS-sandboxed `run_shell` and `run_python` (`python -I`)
//! - Tool policies (`Off` / `Ask` / `Auto`) and output truncation

pub mod fs;
pub mod mcp;
pub mod policy;
pub mod sandbox;
pub mod skills;

pub use mcp::{McpClient, McpServerConfig, McpToolInfo, McpTransport};
pub use policy::{ApprovalMode, ToolRisk, ToolSettings, clean_env, truncate_output};
pub use sandbox::{ExecResult, describe_shell, isolation_label, run_python, run_shell};
pub use skills::{SkillCatalog, SkillEntry};

use core_ipc::{ToolCall, ToolDef};
use serde_json::{Value, json};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Builds OpenAI-compatible `ToolDef` schemas for all enabled built-in tools.
pub fn builtin_tool_defs(settings: &ToolSettings, has_skills: bool) -> Vec<ToolDef> {
    if !settings.agent_enabled {
        return Vec::new();
    }
    let mut tools = Vec::new();
    if settings.fs_read_mode != ApprovalMode::Off {
        tools.push(ToolDef {
            name: "list_files".into(),
            description: "List files in the workspace directory (respects .gitignore).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "subdir": { "type": "string", "description": "Optional relative subdirectory" },
                    "max_entries": { "type": "integer", "description": "Maximum entries (default 200)" }
                }
            }),
        });
        tools.push(ToolDef {
            name: "read_file".into(),
            description: "Read numbered lines from a UTF-8 text file inside the workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Relative path inside workspace" },
                    "offset_line": { "type": "integer", "description": "1-based start line (default 1)" },
                    "limit_lines": { "type": "integer", "description": "Number of lines (default 200)" }
                },
                "required": ["path"]
            }),
        });
        tools.push(ToolDef {
            name: "grep_files".into(),
            description: "Regex search across workspace files (ripgrep engine, respects .gitignore).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Rust regex pattern" },
                    "path": { "type": "string", "description": "Optional relative file or directory" },
                    "case_insensitive": { "type": "boolean" },
                    "max_matches": { "type": "integer", "description": "Maximum matches (default 100)" }
                },
                "required": ["pattern"]
            }),
        });
        if has_skills {
            tools.push(ToolDef {
                name: "load_skill".into(),
                description: "Load the full SKILL.md instructions for an available Agent Skill.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Exact skill name from the catalog" }
                    },
                    "required": ["name"]
                }),
            });
        }
    }
    if settings.fs_write_mode != ApprovalMode::Off {
        tools.push(ToolDef {
            name: "write_file".into(),
            description: "Create or overwrite a text file strictly inside the workspace.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        });
        tools.push(ToolDef {
            name: "edit_file".into(),
            description: "Replace the first exact occurrence of `target` with `replacement` in a workspace file.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "target": { "type": "string" },
                    "replacement": { "type": "string" }
                },
                "required": ["path", "target", "replacement"]
            }),
        });
    }
    if settings.shell_mode != ApprovalMode::Off {
        let shell = describe_shell(&settings.shell_path);
        tools.push(ToolDef {
            name: "run_shell".into(),
            description: format!(
                "Execute a command via {shell} inside the workspace sandbox ({}).",
                isolation_label()
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": format!("Command line in {shell} syntax")
                    }
                },
                "required": ["command"]
            }),
        });
    }
    if settings.python_mode != ApprovalMode::Off {
        tools.push(ToolDef {
            name: "run_python".into(),
            description: "Execute Python code via `python -I` inside the workspace sandbox.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": { "type": "string", "description": "Python source code to run" }
                },
                "required": ["code"]
            }),
        });
    }
    tools
}

pub struct ToolOutcome {
    pub output: String,
    pub is_error: bool,
    pub duration_ms: u64,
}

/// Returns the resolved absolute path if a built-in filesystem tool call targets a path
/// outside `settings.effective_workspace()`, so the UI can prompt for confirmation.
pub fn call_outside_workspace_path(call: &ToolCall, settings: &ToolSettings) -> Option<String> {
    let args: Value = serde_json::from_str(&call.arguments).ok()?;
    let raw = match call.name.as_str() {
        "list_files" => args.get("subdir").and_then(Value::as_str)?,
        "read_file" | "grep_files" | "write_file" | "edit_file" => {
            args.get("path").and_then(Value::as_str)?
        }
        _ => return None,
    };
    let root = settings.effective_workspace();
    fs::outside_workspace_path(&root, raw).map(|p| p.to_string_lossy().into_owned())
}

/// Executes one built-in tool call strictly inside the workspace root.
pub fn execute_builtin(
    call: &ToolCall,
    settings: &ToolSettings,
    skills: &SkillCatalog,
    cancel: &AtomicBool,
    step_tag: &str,
) -> ToolOutcome {
    execute_builtin_with_options(call, settings, skills, cancel, step_tag, false)
}

/// Executes one built-in tool call, optionally allowing filesystem access outside
/// `workspace_root` when the user explicitly approved that call.
pub fn execute_builtin_with_options(
    call: &ToolCall,
    settings: &ToolSettings,
    skills: &SkillCatalog,
    cancel: &AtomicBool,
    step_tag: &str,
    allow_outside_root: bool,
) -> ToolOutcome {
    let started = Instant::now();
    let args: Value = match serde_json::from_str(&call.arguments) {
        Ok(v) => v,
        Err(err) => {
            return ToolOutcome {
                output: format!("Invalid JSON arguments for `{}`: {err}", call.name),
                is_error: true,
                duration_ms: started.elapsed().as_millis() as u64,
            };
        }
    };
    let root = settings.effective_workspace();
    let max_bytes = settings.max_output_bytes.max(512);

    let result: anyhow::Result<String> = match call.name.as_str() {
        "list_files" => {
            let subdir = args.get("subdir").and_then(Value::as_str);
            let max_entries = args
                .get("max_entries")
                .and_then(Value::as_u64)
                .unwrap_or(200) as usize;
            fs::list_files(&root, subdir, max_entries, allow_outside_root)
        }
        "read_file" => match args.get("path").and_then(Value::as_str) {
            Some(path) => {
                let offset = args.get("offset_line").and_then(Value::as_u64).unwrap_or(1) as usize;
                let limit = args
                    .get("limit_lines")
                    .and_then(Value::as_u64)
                    .unwrap_or(200) as usize;
                fs::read_file_lines(&root, path, offset, limit, max_bytes, allow_outside_root)
            }
            None => Err(anyhow::anyhow!("missing required argument `path`")),
        },
        "grep_files" => match args.get("pattern").and_then(Value::as_str) {
            Some(pattern) => {
                let subpath = args.get("path").and_then(Value::as_str);
                let ci = args
                    .get("case_insensitive")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let max_matches = args
                    .get("max_matches")
                    .and_then(Value::as_u64)
                    .unwrap_or(100) as usize;
                fs::grep_files(
                    &root,
                    pattern,
                    subpath,
                    ci,
                    max_matches,
                    max_bytes,
                    allow_outside_root,
                )
            }
            None => Err(anyhow::anyhow!("missing required argument `pattern`")),
        },
        "load_skill" => match args.get("name").and_then(Value::as_str) {
            Some(name) => skills.load_body(name),
            None => Err(anyhow::anyhow!("missing required argument `name`")),
        },
        "write_file" => match (
            args.get("path").and_then(Value::as_str),
            args.get("content").and_then(Value::as_str),
        ) {
            (Some(path), Some(content)) => fs::write_file(&root, path, content, allow_outside_root),
            _ => Err(anyhow::anyhow!(
                "missing required arguments `path` and/or `content`"
            )),
        },
        "edit_file" => match (
            args.get("path").and_then(Value::as_str),
            args.get("target").and_then(Value::as_str),
            args.get("replacement").and_then(Value::as_str),
        ) {
            (Some(path), Some(target), Some(replacement)) => {
                fs::edit_file(&root, path, target, replacement, allow_outside_root)
            }
            _ => Err(anyhow::anyhow!(
                "missing required arguments `path`, `target`, and/or `replacement`"
            )),
        },
        "run_shell" => match args.get("command").and_then(Value::as_str) {
            Some(command) => sandbox::run_shell(command, settings, cancel, step_tag).map(|r| {
                format!(
                    "exit_code={:?} ({} ms)\n{}",
                    r.exit_code, r.duration_ms, r.output
                )
            }),
            None => Err(anyhow::anyhow!("missing required argument `command`")),
        },
        "run_python" => match args.get("code").and_then(Value::as_str) {
            Some(code) => sandbox::run_python(code, settings, cancel, step_tag).map(|r| {
                format!(
                    "exit_code={:?} ({} ms)\n{}",
                    r.exit_code, r.duration_ms, r.output
                )
            }),
            None => Err(anyhow::anyhow!("missing required argument `code`")),
        },
        other => Err(anyhow::anyhow!("unknown built-in tool: {other}")),
    };

    let duration_ms = started.elapsed().as_millis() as u64;
    match result {
        Ok(output) => ToolOutcome {
            output,
            is_error: false,
            duration_ms,
        },
        Err(err) => ToolOutcome {
            output: format!("Error: {err:#}"),
            is_error: true,
            duration_ms,
        },
    }
}
