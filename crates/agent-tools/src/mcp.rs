//! Lightweight synchronous MCP (Model Context Protocol) JSON-RPC 2.0 client (no `tokio`).
//!
//! Supports:
//! - `stdio`: newline-delimited JSON-RPC over child stdin/stdout with zombie protection
//!   (Windows Job Object / Linux `PR_SET_PDEATHSIG`), bounded line reads (`8 MiB`), and
//!   `stderr` drained on a background thread.
//! - Streamable HTTP (`ureq`): `POST` JSON-RPC with optional `Mcp-Session-Id` header,
//!   handling both `application/json` and `text/event-stream` responses.
//!
//! Targets MCP `2025-11-25` handshake (`initialize` -> `notifications/initialized` ->
//! `tools/list` / `tools/call`).

use crate::policy::{ApprovalMode, truncate_output};
use anyhow::{Context, Result, anyhow, bail};
use core_ipc::ToolDef;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MCP_PROTOCOL_VERSION: &str = "2025-11-25";
const MAX_MCP_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_HTTP_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTransport {
    Stdio,
    Http,
}

impl McpTransport {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stdio => "stdio",
            Self::Http => "http",
        }
    }

    pub fn from_db(s: &str) -> Self {
        if s.eq_ignore_ascii_case("http") {
            Self::Http
        } else {
            Self::Stdio
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub id: i64,
    pub name: String,
    pub transport: McpTransport,
    /// Program path for `stdio`, or endpoint URL for `http`.
    pub target: String,
    pub args: Vec<String>,
    /// Extra environment variables (`stdio`) or HTTP headers (`http`).
    pub env: Vec<(String, String)>,
    pub enabled: bool,
    pub approval_mode: ApprovalMode,
}

#[derive(Debug, Clone)]
pub struct McpToolInfo {
    /// Prefixed unique tool name exposed to the model: `mcp_<server>__<tool>`.
    pub qualified_name: String,
    pub server_name: String,
    pub remote_name: String,
    pub definition: ToolDef,
}

struct StdioConn {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    #[allow(dead_code)]
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    #[cfg(windows)]
    _job: Option<std::os::windows::io::OwnedHandle>,
}

impl StdioConn {
    fn spawn(cfg: &McpServerConfig) -> Result<Self> {
        let mut cmd = Command::new(&cfg.target);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            let parent_pid = std::process::id() as libc::pid_t;
            unsafe {
                cmd.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::getppid() != parent_pid {
                        return Err(std::io::Error::other("parent exited before pre_exec"));
                    }
                    Ok(())
                });
            }
        }

        let mut child = cmd.spawn().with_context(|| {
            format!("failed to spawn MCP server `{}` ({})", cfg.name, cfg.target)
        })?;
        #[cfg(windows)]
        let job = attach_kill_on_close_job(&child).ok();

        let stdin = child.stdin.take().expect("piped MCP stdin");
        let stdout = BufReader::new(child.stdout.take().expect("piped MCP stdout"));
        let stderr = child.stderr.take().expect("piped MCP stderr");
        let stderr_tail = Arc::new(Mutex::new(VecDeque::new()));
        let tail_clone = Arc::clone(&stderr_tail);
        let _ = thread::Builder::new()
            .name(format!("mcp-stderr-{}", sanitize_name(&cfg.name)))
            .spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut guard) = tail_clone.lock() {
                        guard.push_back(line);
                        while guard.len() > 64 {
                            guard.pop_front();
                        }
                    }
                }
            });

        Ok(Self {
            child,
            stdin,
            stdout,
            stderr_tail,
            #[cfg(windows)]
            _job: job,
        })
    }

    fn send_json(&mut self, value: &Value) -> Result<()> {
        let mut line = serde_json::to_vec(value)?;
        line.push(b'\n');
        self.stdin.write_all(&line)?;
        self.stdin.flush()?;
        Ok(())
    }

    fn read_response_for(&mut self, expected_id: u64) -> Result<Value> {
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let mut too_long = false;
            loop {
                let available = match self.stdout.fill_buf() {
                    Ok([]) => {
                        if buf.is_empty() {
                            let tail = self
                                .stderr_tail
                                .lock()
                                .ok()
                                .map(|g| g.iter().cloned().collect::<Vec<_>>().join(" | "))
                                .unwrap_or_default();
                            bail!("MCP server closed stdout unexpectedly ({tail})");
                        }
                        break;
                    }
                    Ok(bytes) => bytes,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.into()),
                };
                if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                    let chunk = &available[..=pos];
                    if !too_long && buf.len().saturating_add(chunk.len()) <= MAX_MCP_LINE_BYTES {
                        buf.extend_from_slice(chunk);
                    } else {
                        too_long = true;
                        buf.clear();
                    }
                    self.stdout.consume(pos + 1);
                    break;
                }
                let len = available.len();
                if !too_long && buf.len().saturating_add(len) <= MAX_MCP_LINE_BYTES {
                    buf.extend_from_slice(available);
                } else {
                    too_long = true;
                    buf.clear();
                }
                self.stdout.consume(len);
            }
            if too_long {
                bail!("MCP response line exceeded {MAX_MCP_LINE_BYTES} bytes");
            }
            let text = std::str::from_utf8(&buf).context("MCP server sent non-UTF-8 stdout")?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let msg: Value = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON-RPC from MCP server: {trimmed}"))?;
            // Skip server notifications (messages without matching `id`).
            if msg.get("id").and_then(Value::as_u64) == Some(expected_id) {
                return Ok(msg);
            }
        }
    }
}

impl Drop for StdioConn {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

struct HttpConn {
    url: String,
    headers: Vec<(String, String)>,
    session_id: Option<String>,
    agent: ureq::Agent,
}

impl HttpConn {
    fn new(cfg: &McpServerConfig) -> Self {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .build()
            .into();
        Self {
            url: cfg.target.trim().to_owned(),
            headers: cfg.env.clone(),
            session_id: None,
            agent,
        }
    }

    fn post_json(&mut self, body: &Value, expect_response: bool) -> Result<Option<Value>> {
        let mut req = self
            .agent
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream");
        if let Some(sid) = &self.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let resp = req
            .send(body.to_string())
            .with_context(|| format!("MCP HTTP request to {} failed", self.url))?;
        let (parts, resp_body) = resp.into_parts();
        if let Some(sid) = parts
            .headers
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.session_id = Some(sid.to_owned());
        }
        let status = parts.status.as_u16();
        if !(200..300).contains(&status) {
            let mut buf = Vec::new();
            let _ = resp_body
                .into_reader()
                .take(16 * 1024)
                .read_to_end(&mut buf);
            bail!(
                "MCP HTTP {status}: {}",
                String::from_utf8_lossy(&buf).trim()
            );
        }
        if !expect_response || status == 202 {
            return Ok(None);
        }
        let is_sse = parts
            .headers
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
        let mut raw = Vec::new();
        resp_body
            .into_reader()
            .take(MAX_HTTP_RESPONSE_BYTES)
            .read_to_end(&mut raw)?;
        let text = String::from_utf8_lossy(&raw);
        if is_sse {
            for line in text.lines() {
                if let Some(data) = line.trim().strip_prefix("data:") {
                    let data = data.trim();
                    if !data.is_empty()
                        && let Ok(val) = serde_json::from_str::<Value>(data)
                        && (val.get("result").is_some() || val.get("error").is_some())
                    {
                        return Ok(Some(val));
                    }
                }
            }
            bail!("MCP SSE response contained no JSON-RPC result");
        }
        let val: Value = serde_json::from_str(text.trim())
            .with_context(|| format!("invalid JSON-RPC response from {}", self.url))?;
        Ok(Some(val))
    }
}

enum McpConn {
    Stdio(StdioConn),
    Http(HttpConn),
}

pub struct McpClient {
    config: McpServerConfig,
    conn: McpConn,
    next_id: u64,
    tools: Vec<McpToolInfo>,
}

impl McpClient {
    pub fn connect(config: McpServerConfig) -> Result<Self> {
        let conn = match config.transport {
            McpTransport::Stdio => McpConn::Stdio(StdioConn::spawn(&config)?),
            McpTransport::Http => McpConn::Http(HttpConn::new(&config)),
        };
        let mut client = Self {
            config,
            conn,
            next_id: 1,
            tools: Vec::new(),
        };
        client.handshake()?;
        client.refresh_tools()?;
        Ok(client)
    }

    pub fn config(&self) -> &McpServerConfig {
        &self.config
    }

    pub fn tools(&self) -> &[McpToolInfo] {
        &self.tools
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let resp = match &mut self.conn {
            McpConn::Stdio(conn) => {
                conn.send_json(&msg)?;
                conn.read_response_for(id)?
            }
            McpConn::Http(conn) => conn
                .post_json(&msg, true)?
                .ok_or_else(|| anyhow!("MCP HTTP server returned empty body for `{method}`"))?,
        };
        if let Some(err) = resp.get("error") {
            bail!("MCP `{method}` error: {err}");
        }
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    fn notify(&mut self, method: &str, params: Option<Value>) -> Result<()> {
        let mut obj = serde_json::Map::new();
        obj.insert("jsonrpc".into(), json!("2.0"));
        obj.insert("method".into(), json!(method));
        if let Some(p) = params {
            obj.insert("params".into(), p);
        }
        let msg = Value::Object(obj);
        match &mut self.conn {
            McpConn::Stdio(conn) => conn.send_json(&msg),
            McpConn::Http(conn) => {
                let _ = conn.post_json(&msg, false)?;
                Ok(())
            }
        }
    }

    fn handshake(&mut self) -> Result<()> {
        let _ = self.request(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "NyArness",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        )?;
        self.notify("notifications/initialized", None)?;
        Ok(())
    }

    pub fn refresh_tools(&mut self) -> Result<()> {
        let result = self.request("tools/list", json!({}))?;
        let raw_tools = result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let prefix = sanitize_name(&self.config.name);
        self.tools = raw_tools
            .into_iter()
            .filter_map(|item| {
                let remote_name = item.get("name")?.as_str()?.to_owned();
                let description = item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let parameters = item
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object" }));
                let qualified_name = format!("mcp_{prefix}__{}", sanitize_name(&remote_name));
                Some(McpToolInfo {
                    qualified_name: qualified_name.clone(),
                    server_name: self.config.name.clone(),
                    remote_name,
                    definition: ToolDef {
                        name: qualified_name,
                        description,
                        parameters,
                    },
                })
            })
            .collect();
        Ok(())
    }

    pub fn call_tool(
        &mut self,
        remote_name: &str,
        arguments: Value,
        max_bytes: usize,
    ) -> Result<String> {
        let result = self.request(
            "tools/call",
            json!({
                "name": remote_name,
                "arguments": arguments,
            }),
        )?;
        let is_err = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut parts = Vec::new();
        if let Some(items) = result.get("content").and_then(Value::as_array) {
            for item in items {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    parts.push(text.to_owned());
                } else {
                    parts.push(item.to_string());
                }
            }
        }
        let body = if parts.is_empty() {
            result.to_string()
        } else {
            parts.join("\n")
        };
        let truncated = truncate_output(&body, max_bytes.max(512), None);
        if is_err {
            bail!("{truncated}");
        }
        Ok(truncated)
    }
}

fn sanitize_name(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "srv".into() } else { s }
}

#[cfg(windows)]
fn attach_kill_on_close_job(child: &Child) -> Result<std::os::windows::io::OwnedHandle> {
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows::core::PCWSTR;

    let raw_job =
        unsafe { CreateJobObjectW(None, PCWSTR::null()) }.context("CreateJobObjectW failed")?;
    let job = unsafe { OwnedHandle::from_raw_handle(raw_job.0) };
    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    unsafe {
        SetInformationJobObject(
            HANDLE(job.as_raw_handle()),
            JobObjectExtendedLimitInformation,
            &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    }?;
    unsafe {
        AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle()))
    }?;
    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn stdio_mcp_handshake_list_and_call() {
        let script = r#"
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if mid is None:
        continue
    if method == "initialize":
        resp = {"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"mock","version":"0.1"}}}
    elif method == "tools/list":
        resp = {"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"echo_upper","description":"Uppercase text","inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}]}}
    elif method == "tools/call":
        txt = msg["params"]["arguments"]["text"].upper()
        resp = {"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":txt}]}}
    else:
        resp = {"jsonrpc":"2.0","id":mid,"error":{"code":-32601,"message":"unknown"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        let py = if cfg!(windows) { "python" } else { "python3" };
        let cfg = McpServerConfig {
            id: 1,
            name: "test-srv".into(),
            transport: McpTransport::Stdio,
            target: py.into(),
            args: vec!["-I".into(), "-c".into(), script.into()],
            env: Vec::new(),
            enabled: true,
            approval_mode: ApprovalMode::Ask,
        };
        let mut client = McpClient::connect(cfg).expect("connect mock stdio MCP server");
        assert_eq!(client.tools().len(), 1);
        assert_eq!(client.tools()[0].qualified_name, "mcp_test-srv__echo_upper");
        let out = client
            .call_tool("echo_upper", json!({"text": "nyarness"}), 4096)
            .unwrap();
        assert_eq!(out, "NYARNESS");
    }

    #[test]
    fn http_mcp_handshake_list_and_call() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&stream);
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line == "\n" || line.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                let mid = req.get("id").and_then(Value::as_u64);
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let resp_body = match method {
                    "initialize" => json!({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}}}}).to_string(),
                    "notifications/initialized" => {
                        let _ = stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    "tools/list" => json!({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"ping","description":"Ping","inputSchema":{"type":"object"}}]}}).to_string(),
                    "tools/call" => json!({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":"pong"}]}}).to_string(),
                    _ => json!({"jsonrpc":"2.0","id":mid,"error":{"code":-32601,"message":"unknown"}}).to_string(),
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    resp_body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(resp_body.as_bytes());
            }
        });

        let cfg = McpServerConfig {
            id: 2,
            name: "http-srv".into(),
            transport: McpTransport::Http,
            target: format!("http://{addr}/mcp"),
            args: Vec::new(),
            env: Vec::new(),
            enabled: true,
            approval_mode: ApprovalMode::Ask,
        };
        let mut client = McpClient::connect(cfg).expect("connect mock HTTP MCP server");
        assert_eq!(client.tools().len(), 1);
        let out = client.call_tool("ping", json!({}), 4096).unwrap();
        assert_eq!(out, "pong");
        handle.join().unwrap();
    }
}
