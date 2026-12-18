//! Pure helpers for the multi-step agent loop, volatile time markers, context compaction,
//! file attachment encoding and MCP config parsing.

use agent_tools::{ApprovalMode, McpServerConfig, McpTransport, describe_shell};
use core_ipc::ChatMessage as WireChatMessage;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use storage_sqlite::McpServerRow;

/// Formats the current wall-clock UTC time as `YYYY-MM-DD HH:MM:SS UTC`.
pub fn utc_timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    utc_timestamp_from_unix(secs)
}

/// Pure civil-date conversion (Howard Hinnant algorithm) avoiding extra date dependencies.
pub fn utc_timestamp_from_unix(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let minute = (sod % 3600) / 60;
    let second = sod % 60;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}:{second:02} UTC")
}

/// Appends a volatile step/time marker only to the last `user` or `tool` message in a
/// cloned wire history so the static system prompt + tool definitions keep their KV cache.
pub fn with_volatile_marker(
    messages: &[WireChatMessage],
    step: usize,
    max_steps: usize,
    elapsed_secs: u64,
    timestamp: &str,
) -> Vec<WireChatMessage> {
    let mut cloned = messages.to_vec();
    let marker = format!("\n\n[step {step}/{max_steps} | elapsed {elapsed_secs}s | {timestamp}]");
    if let Some(last) = cloned
        .iter_mut()
        .rev()
        .find(|m| m.role == "user" || m.role == "tool")
    {
        last.content.push_str(&marker);
    }
    cloned
}

/// Rough token estimate (`chars / 4`) matching the GUI header display.
pub fn estimate_wire_tokens(messages: &[WireChatMessage]) -> usize {
    messages
        .iter()
        .map(|m| {
            let calls_len = m
                .tool_calls
                .as_ref()
                .map(|c| {
                    c.iter()
                        .map(|tc| tc.name.len() + tc.arguments.len() + 24)
                        .sum::<usize>()
                })
                .unwrap_or(0);
            (m.content.chars().count() + calls_len) / 4 + 4
        })
        .sum()
}

/// Compacts older `role == "tool"` messages (keeping the most recent 2 intact) when
/// estimated context usage exceeds `threshold_pct`% of `n_ctx`. Returns compacted count.
pub fn compact_tool_messages(
    messages: &mut [WireChatMessage],
    n_ctx: u32,
    threshold_pct: u8,
) -> usize {
    let pct = threshold_pct.clamp(20, 98) as usize;
    let budget = ((n_ctx.max(512) as usize) * pct) / 100;
    if estimate_wire_tokens(messages) <= budget {
        return 0;
    }
    let tool_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "tool")
        .map(|(i, _)| i)
        .collect();
    if tool_indices.len() <= 2 {
        return 0;
    }
    let keep_from = tool_indices.len() - 2;
    let mut compacted = 0usize;
    for &idx in &tool_indices[..keep_from] {
        let len = messages[idx].content.len();
        if len <= 220 {
            continue;
        }
        let hint = messages[idx]
            .content
            .lines()
            .find(|l| l.contains("full output saved to"))
            .map(|l| format!(" ({})", l.trim()))
            .unwrap_or_default();
        let tool_name = messages[idx].name.as_deref().unwrap_or("tool");
        messages[idx].content = format!(
            "[compacted earlier output from `{tool_name}`: {len} bytes omitted to preserve context{hint}]"
        );
        compacted += 1;
        if estimate_wire_tokens(messages) <= budget {
            break;
        }
    }
    compacted
}

/// Encodes one attached file for the model turn: small UTF-8 text files are inlined;
/// larger or binary files pass path, size and a tool hint.
pub fn format_attachment_context(
    path: &str,
    name: &str,
    size_bytes: u64,
    inline_max_bytes: usize,
) -> String {
    let limit = inline_max_bytes.max(512) as u64;
    if size_bytes <= limit
        && let Ok(bytes) = fs::read(path)
        && let Ok(text) = std::str::from_utf8(&bytes)
        && !text.contains('\0')
    {
        return format!(
            "<attached_file name=\"{name}\" path=\"{path}\" size=\"{size_bytes}\">\n{text}\n</attached_file>"
        );
    }
    format!(
        "<attached_file name=\"{name}\" path=\"{path}\" size=\"{size_bytes}\" inlined=\"false\">\n\
         File is large or binary; inspect it with read_file, grep_files, or run_python if needed.\n\
         </attached_file>"
    )
}

pub fn guess_mime_hint(path: &Path) -> String {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some(
            "rs" | "py" | "js" | "ts" | "toml" | "json" | "yaml" | "yml" | "md" | "txt" | "c"
            | "cpp" | "h" | "hpp" | "go" | "java" | "sh" | "ps1" | "csv" | "log",
        ) => "text".into(),
        Some("png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp") => "image".into(),
        Some("pdf") => "pdf".into(),
        _ => "file".into(),
    }
}

pub fn approval_mode_from_db(raw: &str) -> ApprovalMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => ApprovalMode::Off,
        "auto" => ApprovalMode::Auto,
        _ => ApprovalMode::Ask,
    }
}

pub fn approval_mode_to_db(mode: ApprovalMode) -> &'static str {
    match mode {
        ApprovalMode::Off => "off",
        ApprovalMode::Ask => "ask",
        ApprovalMode::Auto => "auto",
    }
}

/// Parses whitespace/newline-separated CLI arguments (supporting basic `"..."` quoting).
pub fn parse_args_text(text: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => in_quotes = !in_quotes,
            c if c.is_whitespace() && !in_quotes => {
                if !cur.is_empty() {
                    args.push(std::mem::take(&mut cur));
                }
            }
            '\\' if in_quotes => {
                if let Some(&next) = chars.peek()
                    && (next == '"' || next == '\\')
                {
                    cur.push(chars.next().unwrap());
                } else {
                    cur.push('\\');
                }
            }
            other => cur.push(other),
        }
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    args
}

/// Parses `KEY=VALUE` lines (ignoring blank lines and `#` comments).
pub fn parse_env_text(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            let (k, v) = trimmed.split_once('=')?;
            let key = k.trim();
            if key.is_empty() {
                None
            } else {
                Some((key.to_owned(), v.trim().to_owned()))
            }
        })
        .collect()
}

pub fn format_args_text(args: &[String]) -> String {
    args.iter()
        .map(|a| {
            if a.contains(' ') {
                format!("\"{a}\"")
            } else {
                a.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn format_env_text(env: &[(String, String)]) -> String {
    env.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn mcp_row_to_config(row: &McpServerRow) -> McpServerConfig {
    let args: Vec<String> = serde_json::from_str(&row.args_json).unwrap_or_default();
    let env: Vec<(String, String)> = serde_json::from_str(&row.env_json).unwrap_or_default();
    McpServerConfig {
        id: row.id,
        name: row.name.clone(),
        transport: McpTransport::from_db(&row.transport),
        target: row.command_or_url.clone(),
        args,
        env,
        enabled: row.enabled,
        approval_mode: approval_mode_from_db(&row.approval_mode),
    }
}

pub fn default_skill_roots(workspace_root: &str) -> Vec<String> {
    let mut roots = Vec::new();
    #[cfg(target_os = "windows")]
    if let Some(appdata) = std::env::var_os("APPDATA") {
        roots.push(
            PathBuf::from(appdata)
                .join("NyArness")
                .join("skills")
                .to_string_lossy()
                .into_owned(),
        );
    }
    #[cfg(not(target_os = "windows"))]
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        roots.push(
            PathBuf::from(xdg)
                .join("nyarness")
                .join("skills")
                .to_string_lossy()
                .into_owned(),
        );
    } else if let Some(home) = std::env::var_os("HOME") {
        roots.push(
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("nyarness")
                .join("skills")
                .to_string_lossy()
                .into_owned(),
        );
    }
    let ws = workspace_root.trim();
    if !ws.is_empty() {
        roots.push(
            PathBuf::from(ws)
                .join(".agents")
                .join("skills")
                .to_string_lossy()
                .into_owned(),
        );
    }
    roots
}

/// Builds concise, static environment guidance so small local models use the right OS
/// filesystem conventions and shell syntax without wasting tool steps on POSIX commands.
pub fn describe_runtime_env(workspace_root: &str, shell_path: &str) -> String {
    let ws = workspace_root.trim();
    let shell = describe_shell(shell_path);
    #[cfg(windows)]
    {
        let syntax_hint = if shell_path.trim().to_ascii_lowercase().contains("cmd") {
            "Use Windows cmd.exe syntax in `run_shell` (do not assume bash/POSIX commands)."
        } else {
            "Use Windows PowerShell syntax in `run_shell`: separate commands with `;` (not `&&`/`||`) \
             and use PowerShell cmdlets (`Get-ChildItem`, `Get-Content`, `Select-String`, `Remove-Item`) \
             instead of POSIX/bash commands (`ls -la`, `rm -rf`, `grep`, `head`, `tail`)."
        };
        format!(
            "Environment: OS=Windows; Workspace=`{ws}`; Shell={shell}.\n\
             Use Windows filesystem paths (drive letters like `C:\\...`, backslashes `\\`; \
             relative paths resolve from Workspace).\n\
             {syntax_hint}\n\
             Prefer built-in `list_files`, `read_file`, and `grep_files` over `run_shell` \
             for inspecting or searching workspace files. \
             Paths outside Workspace are allowed only after user confirmation (the app will prompt automatically)."
        )
    }
    #[cfg(not(windows))]
    {
        format!(
            "Environment: OS={}; Workspace=`{ws}`; Shell={shell}.\n\
             Use POSIX filesystem paths (forward slashes `/`; relative paths resolve from Workspace).\n\
             Prefer built-in `list_files`, `read_file`, and `grep_files` over `run_shell` \
             for inspecting or searching workspace files. \
             Paths outside Workspace are allowed only after user confirmation (the app will prompt automatically).",
            std::env::consts::OS
        )
    }
}

/// Builds the static system prompt suffix for tool calling and Agent Skills without
/// embedding volatile timestamps or step counters.
pub fn build_static_system_prompt(
    user_system_prompt: &str,
    skill_manifest: Option<&str>,
    env_info: Option<&str>,
    has_tools: bool,
) -> String {
    let mut sections = Vec::new();
    if !user_system_prompt.trim().is_empty() {
        sections.push(user_system_prompt.trim().to_owned());
    }
    if has_tools {
        sections.push(
            "You have access to local tools for reading/searching/editing workspace files, \
             loading skills, running sandboxed shell/Python commands, and calling connected MCP tools. \
             Use tools when factual inspection or execution is needed; cite paths and results honestly. \
             If a tool call fails or is rejected, adapt or explain clearly rather than retrying identically."
                .into(),
        );
    }
    if let Some(env) = env_info
        && !env.trim().is_empty()
    {
        sections.push(env.trim().to_owned());
    }
    if let Some(manifest) = skill_manifest
        && !manifest.trim().is_empty()
    {
        sections.push(manifest.trim().to_owned());
    }
    sections.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_known_unix_timestamps() {
        assert_eq!(utc_timestamp_from_unix(0), "1970-01-01 00:00:00 UTC");
        assert_eq!(
            utc_timestamp_from_unix(1_767_225_599),
            "2025-12-31 23:59:59 UTC"
        );
    }

    #[test]
    fn volatile_marker_preserves_system_prompt() {
        let msgs = vec![
            WireChatMessage::new("system", "Static rules."),
            WireChatMessage::new("user", "Inspect Cargo.toml"),
        ];
        let marked = with_volatile_marker(&msgs, 2, 12, 7, "2026-12-19 01:00:00 UTC");
        assert_eq!(marked[0].content, "Static rules.");
        assert!(marked[1].content.contains("step 2/12"));
        assert!(marked[1].content.contains("elapsed 7s"));
        assert!(marked[1].content.contains("2026-12-19 01:00:00 UTC"));
    }

    #[test]
    fn compacts_only_older_tool_outputs_over_budget() {
        let big = "line\n".repeat(400);
        let mut msgs = vec![
            WireChatMessage::new("system", "sys"),
            WireChatMessage::new("user", "go"),
            WireChatMessage::tool_result("c1", "grep_files", big.clone()),
            WireChatMessage::tool_result("c2", "read_file", big.clone()),
            WireChatMessage::tool_result("c3", "run_shell", big),
        ];
        let compacted = compact_tool_messages(&mut msgs, 1024, 50);
        assert_eq!(compacted, 1);
        assert!(msgs[2].content.contains("compacted earlier output"));
        assert!(!msgs[3].content.contains("compacted earlier output"));
        assert!(!msgs[4].content.contains("compacted earlier output"));
    }

    #[test]
    fn parses_args_and_env_text() {
        assert_eq!(
            parse_args_text("-I -c \"print('hi there')\""),
            vec!["-I", "-c", "print('hi there')"]
        );
        assert_eq!(
            parse_env_text("# comment\nFOO=bar\n EMPTY = val = 2 \n"),
            vec![
                ("FOO".into(), "bar".into()),
                ("EMPTY".into(), "val = 2".into())
            ]
        );
    }

    #[test]
    fn static_system_prompt_includes_os_shell_and_workspace_guidance() {
        let env = describe_runtime_env(r"C:\NyArness", "");
        let prompt = build_static_system_prompt(
            "Base prompt.",
            Some("Available Agent Skills:\n- demo: test"),
            Some(&env),
            true,
        );
        assert!(prompt.contains("Base prompt."));
        assert!(prompt.contains(r"C:\NyArness"));
        assert!(prompt.contains("Available Agent Skills:"));
        #[cfg(windows)]
        {
            assert!(prompt.contains("Windows PowerShell"));
            assert!(prompt.contains("Windows filesystem paths"));
            assert!(prompt.contains("not `&&`/`||`"));
        }
        #[cfg(not(windows))]
        {
            assert!(prompt.contains("POSIX filesystem paths"));
        }
    }
}
