use backend_openai::{OpenAiConfig, OpenAiDriver};
use core_ipc::{
    BackendDriver, ChatMessage, LoadConfig, SamplingParams, ToolCall, ToolDef, UiCommand,
    WorkerEvent,
};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

struct MockResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    content_length: Option<usize>,
    parts: Vec<(Duration, String)>,
}

impl MockResponse {
    fn new(
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        body: impl Into<String>,
    ) -> Self {
        let body = body.into();
        Self {
            status,
            reason,
            content_type,
            content_length: Some(body.len()),
            parts: vec![(Duration::ZERO, body)],
        }
    }

    fn stream(body: impl Into<String>) -> Self {
        Self::new(200, "OK", "text/event-stream", body)
    }

    fn json(status: u16, reason: &'static str, body: impl Into<String>) -> Self {
        Self::new(status, reason, "application/json", body)
    }

    fn delayed_stream(parts: Vec<(Duration, String)>) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/event-stream",
            content_length: None,
            parts,
        }
    }
}

struct CapturedRequest {
    request_line: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl CapturedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

fn start_server(response: MockResponse) -> (String, Receiver<CapturedRequest>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept request");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let captured = read_request(&stream);
        let _ = tx.send(captured);
        write_response(&mut stream, &response);
    });
    (format!("http://127.0.0.1:{port}/v1"), rx, handle)
}

fn read_request(stream: &TcpStream) -> CapturedRequest {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    reader.read_line(&mut request_line).unwrap();

    let mut headers = Vec::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim().to_owned();
            if name == "content-length" {
                content_length = value.parse().unwrap_or(0);
            }
            headers.push((name, value));
        }
    }

    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).unwrap();
    CapturedRequest {
        request_line: request_line.trim_end().to_owned(),
        headers,
        body: String::from_utf8(body).unwrap(),
    }
}

fn write_response(stream: &mut TcpStream, response: &MockResponse) {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\n",
        response.status, response.reason, response.content_type
    );
    if let Some(len) = response.content_length {
        head.push_str(&format!("Content-Length: {len}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes()).unwrap();
    stream.flush().unwrap();

    for (delay, part) in &response.parts {
        if !delay.is_zero() {
            thread::sleep(*delay);
        }
        if stream.write_all(part.as_bytes()).is_err() {
            break; // client disconnected or cancelled
        }
        let _ = stream.flush();
    }
}

fn sse_body(chunks: &[Value]) -> String {
    let mut out = String::new();
    for chunk in chunks {
        out.push_str("data: ");
        out.push_str(&chunk.to_string());
        out.push_str("\n\n");
    }
    out.push_str("data: [DONE]\n\n");
    out
}

fn recv_raw(driver: &impl BackendDriver) -> WorkerEvent {
    driver
        .events()
        .recv_timeout(Duration::from_secs(15))
        .expect("timed out waiting for driver event")
}

fn recv_until(
    driver: &impl BackendDriver,
    what: &str,
    mut predicate: impl FnMut(&WorkerEvent) -> bool,
) -> WorkerEvent {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "timed out waiting for {what}");
        match driver.events().recv_timeout(remaining) {
            Ok(WorkerEvent::Error {
                req_id,
                code,
                message,
            }) => panic!(
                "unexpected error while waiting for {what}: req_id={req_id:?} code={code} message={message}"
            ),
            Ok(event) if predicate(&event) => return event,
            Ok(_) => {}
            Err(err) => panic!("event channel ended while waiting for {what}: {err}"),
        }
    }
}

fn expect_error(driver: &impl BackendDriver, req_id: Option<u64>, code: &str) -> String {
    loop {
        match recv_raw(driver) {
            WorkerEvent::Error {
                req_id: got_req,
                code: got_code,
                message,
            } => {
                assert_eq!(got_req, req_id);
                assert_eq!(got_code, code);
                return message;
            }
            event => {
                let is_noise = matches!(event, WorkerEvent::Log { .. });
                assert!(is_noise, "expected error `{code}`, got {event:?}");
            }
        }
    }
}

struct Stats {
    prompt_tokens: u32,
    prompt_ms: f64,
    eval_tokens: u32,
    eval_ms: f64,
    kv_used_tokens: u32,
    stop_reason: String,
}

fn collect_generation(driver: &impl BackendDriver, req_id: u64) -> (String, u32, Stats) {
    let mut text = String::new();
    let mut chunk_count = 0u32;
    loop {
        match recv_raw(driver) {
            WorkerEvent::Token {
                req_id: got,
                text: piece,
            } => {
                assert_eq!(got, req_id);
                text.push_str(&piece);
                chunk_count += 1;
            }
            WorkerEvent::GenerationStats {
                req_id: got,
                prompt_tokens,
                prompt_ms,
                eval_tokens,
                eval_ms,
                kv_used_tokens,
                stop_reason,
            } => {
                assert_eq!(got, req_id);
                return (
                    text,
                    chunk_count,
                    Stats {
                        prompt_tokens,
                        prompt_ms,
                        eval_tokens,
                        eval_ms,
                        kv_used_tokens,
                        stop_reason,
                    },
                );
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    }
}

fn probe_and_load(driver: &mut OpenAiDriver, req_id: u64) {
    driver.send(UiCommand::Probe).unwrap();
    match recv_until(driver, "Capabilities", |event| {
        matches!(event, WorkerEvent::Capabilities { .. })
    }) {
        WorkerEvent::Capabilities {
            backend,
            devices,
            supports_tensor_override,
            supports_kv_quant,
            supports_tools,
            ..
        } => {
            assert_eq!(backend, "openai");
            assert!(devices.is_empty());
            assert!(!supports_tensor_override);
            assert!(!supports_kv_quant);
            assert!(supports_tools);
        }
        other => panic!("unexpected event: {other:?}"),
    }

    driver
        .send(UiCommand::LoadModel {
            req_id,
            cfg: LoadConfig::new("ignored-by-remote-backend.gguf"),
        })
        .unwrap();
    match recv_until(driver, "Loaded", |event| {
        matches!(event, WorkerEvent::Loaded { .. })
    }) {
        WorkerEvent::Loaded {
            req_id: got,
            placement,
            load_ms,
        } => {
            assert_eq!(got, req_id);
            assert_eq!(placement.total_layers, 0);
            assert_eq!(placement.offloaded_layers, 0);
            assert!(placement.devices.is_empty());
            assert!(!placement.exact_from_backend);
            assert_eq!(load_ms, 0);
        }
        other => panic!("unexpected event: {other:?}"),
    }
}

#[test]
fn streams_sse_tokens_usage_and_sends_standard_request() {
    let body = sse_body(&[
        json!({"choices":[{"delta":{"role":"assistant"}}]}),
        json!({"choices":[{"delta":{"content":"Hello"}}]}),
        json!({"choices":[{"delta":{"content":" world"}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
        json!({"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}),
    ]);
    let (base_url, requests, server) = start_server(MockResponse::stream(body));
    let config = OpenAiConfig::new(base_url, "test-model").with_api_key("sk-test");
    let mut driver = OpenAiDriver::new(config).unwrap();
    assert_eq!(BackendDriver::id(&driver), "openai");
    assert_eq!(driver.worker_pid(), None);

    probe_and_load(&mut driver, 1);
    let sampling = SamplingParams {
        max_tokens: 16,
        temperature: 0.2,
        top_p: 0.9,
        seed: Some(42),
        stop: vec!["END".into()],
        ..SamplingParams::default()
    };
    driver
        .send(UiCommand::Generate {
            req_id: 2,
            prompt: "Say hello".into(),
            messages: None,
            tools: None,
            sampling,
        })
        .unwrap();
    let (text, chunks, stats) = collect_generation(&driver, 2);

    assert_eq!(text, "Hello world");
    assert_eq!(chunks, 2, "only non-empty content deltas become tokens");
    assert_eq!(stats.prompt_tokens, 7);
    assert_eq!(
        stats.eval_tokens, 2,
        "usage completion_tokens wins over chunk count"
    );
    assert_eq!(stats.kv_used_tokens, 0);
    assert_eq!(stats.stop_reason, "stop");
    assert!(stats.prompt_ms >= 0.0 && stats.prompt_ms.is_finite());
    assert!(stats.eval_ms >= 0.0 && stats.eval_ms.is_finite());

    let captured = requests
        .recv_timeout(Duration::from_secs(5))
        .expect("server captured request");
    server.join().unwrap();

    assert_eq!(captured.request_line, "POST /v1/chat/completions HTTP/1.1");
    assert_eq!(captured.header("authorization"), Some("Bearer sk-test"));
    assert_eq!(captured.header("content-type"), Some("application/json"));

    let payload: Value = serde_json::from_str(&captured.body).unwrap();
    assert_eq!(payload["model"], "test-model");
    assert_eq!(payload["stream"], true);
    assert_eq!(
        payload["messages"],
        json!([{"role":"user","content":"Say hello"}])
    );
    assert_eq!(payload["max_tokens"], 16);
    assert!((payload["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);
    assert!((payload["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-6);
    assert_eq!(payload["seed"], 42);
    assert_eq!(payload["stop"], json!(["END"]));
    for omitted in ["top_k", "min_p", "repeat_penalty"] {
        assert!(payload.get(omitted).is_none(), "{omitted} must not be sent");
    }

    drop(driver);
}

#[test]
fn plain_json_response_is_supported_as_a_fallback() {
    let body = json!({
        "choices": [{
            "message": {"role": "assistant", "content": "Non-stream reply"},
            "finish_reason": "length"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2}
    })
    .to_string();
    let (base_url, requests, server) = start_server(MockResponse::json(200, "OK", body));
    let mut driver = OpenAiDriver::new(OpenAiConfig::new(base_url, "json-model")).unwrap();

    probe_and_load(&mut driver, 10);
    driver
        .send(UiCommand::Generate {
            req_id: 11,
            prompt: "Hi".into(),
            messages: None,
            tools: None,
            sampling: SamplingParams::default(),
        })
        .unwrap();
    let (text, chunks, stats) = collect_generation(&driver, 11);

    assert_eq!(text, "Non-stream reply");
    assert_eq!(chunks, 1);
    assert_eq!(stats.prompt_tokens, 3);
    assert_eq!(stats.eval_tokens, 2);
    assert_eq!(stats.kv_used_tokens, 0);
    assert_eq!(stats.stop_reason, "length");
    assert!(stats.prompt_ms >= 0.0 && stats.prompt_ms.is_finite());
    assert_eq!(
        stats.eval_ms, 0.0,
        "non-stream responses cannot split prefill/eval timing"
    );

    let captured = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    server.join().unwrap();
    assert_eq!(captured.header("authorization"), None, "no key configured");
    let payload: Value = serde_json::from_str(&captured.body).unwrap();
    assert!(
        payload.get("seed").is_none(),
        "absent seed must be omitted, not null"
    );
    assert!(payload.get("stop").is_none(), "empty stop must be omitted");
    assert_eq!(payload["model"], "json-model");

    drop(driver);
}

#[test]
fn http_errors_are_reported_and_the_generation_slot_recovers() {
    let body = json!({"error": {"message": "Incorrect API key provided"}}).to_string();
    let (base_url, requests, server) = start_server(MockResponse::json(401, "Unauthorized", body));
    let mut driver = OpenAiDriver::new(OpenAiConfig::new(base_url, "test-model")).unwrap();

    probe_and_load(&mut driver, 20);
    driver
        .send(UiCommand::Generate {
            req_id: 21,
            prompt: "will fail".into(),
            messages: None,
            tools: None,
            sampling: SamplingParams::default(),
        })
        .unwrap();
    let message = expect_error(&driver, Some(21), "http_401");
    assert!(
        message.contains("Incorrect API key provided"),
        "unexpected error message: {message}"
    );

    let captured = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    server.join().unwrap();
    assert_eq!(captured.header("authorization"), None);
    assert_eq!(captured.request_line, "POST /v1/chat/completions HTTP/1.1");

    // The slot was cleared on error: a second request is attempted (and fails to
    // connect because the one-shot mock server is gone) rather than returning "busy".
    driver
        .send(UiCommand::Generate {
            req_id: 22,
            prompt: "second try".into(),
            messages: None,
            tools: None,
            sampling: SamplingParams::default(),
        })
        .unwrap();
    let message = expect_error(&driver, Some(22), "request_failed");
    assert!(!message.is_empty());

    drop(driver);
}

#[test]
fn cancel_mid_stream_ends_with_cancelled_stats_before_the_next_chunk() {
    let parts = vec![
        (
            Duration::ZERO,
            "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n".to_owned(),
        ),
        (
            Duration::from_millis(250),
            "data: {\"choices\":[{\"delta\":{\"content\":\"second\"}}]}\n\n".to_owned(),
        ),
        (
            Duration::ZERO,
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                .to_owned(),
        ),
    ];
    let (base_url, _requests, server) = start_server(MockResponse::delayed_stream(parts));
    let mut driver = OpenAiDriver::new(OpenAiConfig::new(base_url, "slow-model")).unwrap();

    probe_and_load(&mut driver, 30);
    let sampling = SamplingParams {
        max_tokens: 100,
        ..SamplingParams::default()
    };
    driver
        .send(UiCommand::Generate {
            req_id: 31,
            prompt: "cancel me".into(),
            messages: None,
            tools: None,
            sampling,
        })
        .unwrap();

    match recv_until(&driver, "first token", |event| {
        matches!(event, WorkerEvent::Token { req_id: 31, .. })
    }) {
        WorkerEvent::Token { text, .. } => assert_eq!(text, "first"),
        other => panic!("unexpected event: {other:?}"),
    }
    driver.send(UiCommand::Cancel { req_id: 31 }).unwrap();

    let mut tokens_after_cancel = 0u32;
    let stats = loop {
        match recv_raw(&driver) {
            WorkerEvent::Token { req_id, .. } => {
                assert_eq!(req_id, 31);
                tokens_after_cancel += 1;
            }
            WorkerEvent::GenerationStats {
                req_id,
                prompt_tokens,
                eval_tokens,
                kv_used_tokens,
                stop_reason,
                ..
            } => {
                assert_eq!(req_id, 31);
                break (prompt_tokens, eval_tokens, kv_used_tokens, stop_reason);
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    };

    assert_eq!(
        tokens_after_cancel, 0,
        "no token may be emitted after cancellation"
    );
    assert_eq!(stats.0, 0, "server sent no usage block");
    assert_eq!(
        stats.1, 1,
        "one chunk was emitted before cancel; no usage => chunk count"
    );
    assert_eq!(stats.2, 0);
    assert_eq!(stats.3, "cancelled");

    server.join().unwrap();
    drop(driver);
}

#[test]
fn structured_messages_preserve_system_user_assistant_roles() {
    let body = sse_body(&[
        json!({"choices":[{"delta":{"content":"ok"}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]}),
    ]);
    let (base_url, requests, server) = start_server(MockResponse::stream(body));
    let mut driver = OpenAiDriver::new(OpenAiConfig::new(base_url, "chat-model")).unwrap();

    probe_and_load(&mut driver, 40);
    driver
        .send(UiCommand::Generate {
            req_id: 41,
            prompt: "flattened prompt ignored by openai".into(),
            messages: Some(vec![
                ChatMessage::new("system", "You are terse."),
                ChatMessage::new("user", "First"),
                ChatMessage::new("assistant", "Reply"),
                ChatMessage::new("user", "Second"),
            ]),
            tools: None,
            sampling: SamplingParams::default(),
        })
        .unwrap();
    let (text, _, stats) = collect_generation(&driver, 41);
    assert_eq!(text, "ok");
    assert_eq!(stats.stop_reason, "stop");

    let captured = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    server.join().unwrap();
    let payload: Value = serde_json::from_str(&captured.body).unwrap();
    assert_eq!(
        payload["messages"],
        json!([
            {"role":"system","content":"You are terse."},
            {"role":"user","content":"First"},
            {"role":"assistant","content":"Reply"},
            {"role":"user","content":"Second"}
        ])
    );
    drop(driver);
}

#[test]
fn streams_tool_calls_and_serializes_tool_result_turns() {
    let body = sse_body(&[
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"grep_files","arguments":"{\"pat"}}]}}]}),
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"tern\":\"main\"}"}}]}}]}),
        json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
    ]);
    let (base_url, requests, server) = start_server(MockResponse::stream(body));
    let mut driver = OpenAiDriver::new(OpenAiConfig::new(base_url, "tool-model")).unwrap();

    probe_and_load(&mut driver, 50);
    driver
        .send(UiCommand::Generate {
            req_id: 51,
            prompt: "ignored".into(),
            messages: Some(vec![
                ChatMessage::new("user", "find main"),
                ChatMessage::assistant_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call_prev".into(),
                        name: "list_files".into(),
                        arguments: "{}".into(),
                    }],
                ),
                ChatMessage::tool_result("call_prev", "list_files", "src/main.rs"),
            ]),
            tools: Some(vec![ToolDef {
                name: "grep_files".into(),
                description: "Search files".into(),
                parameters: json!({"type":"object","properties":{"pattern":{"type":"string"}}}),
            }]),
            sampling: SamplingParams::default(),
        })
        .unwrap();

    let mut got_calls = Vec::new();
    let stop_reason = loop {
        match recv_raw(&driver) {
            WorkerEvent::ToolCalls { req_id: 51, calls } => got_calls = calls,
            WorkerEvent::GenerationStats {
                req_id: 51,
                stop_reason,
                ..
            } => break stop_reason,
            WorkerEvent::Error { code, message, .. } => {
                panic!("unexpected error {code}: {message}")
            }
            _ => {}
        }
    };
    assert_eq!(stop_reason, "tool_calls");
    assert_eq!(got_calls.len(), 1);
    assert_eq!(got_calls[0].id, "call_abc");
    assert_eq!(got_calls[0].name, "grep_files");
    assert_eq!(got_calls[0].arguments, r#"{"pattern":"main"}"#);

    let captured = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    server.join().unwrap();
    let payload: Value = serde_json::from_str(&captured.body).unwrap();
    assert_eq!(payload["tool_choice"], "auto");
    assert_eq!(payload["tools"][0]["function"]["name"], "grep_files");
    assert_eq!(payload["messages"][1]["tool_calls"][0]["id"], "call_prev");
    assert_eq!(payload["messages"][2]["role"], "tool");
    assert_eq!(payload["messages"][2]["tool_call_id"], "call_prev");
    drop(driver);
}
