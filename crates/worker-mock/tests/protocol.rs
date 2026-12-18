use core_ipc::{BackendDriver, LoadConfig, SamplingParams, UiCommand, WorkerEvent};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use worker_host::{WorkerProcess, WorkerSpec};

const MOCK_BIN: &str = env!("CARGO_BIN_EXE_worker-mock");

fn spec(load_ms: u64, prefill_ms: u64, token_ms: u64) -> WorkerSpec {
    WorkerSpec::new("worker-mock", MOCK_BIN)
        .env("NYARNESS_MOCK_LOAD_MS", load_ms.to_string())
        .env("NYARNESS_MOCK_PREFILL_MS", prefill_ms.to_string())
        .env("NYARNESS_MOCK_TOKEN_MS", token_ms.to_string())
        .log_capacity(64)
}

fn load_cfg(n_gpu_layers: i32) -> LoadConfig {
    let mut cfg = LoadConfig::new("mock-model.gguf");
    cfg.n_ctx = 4096;
    cfg.n_gpu_layers = n_gpu_layers;
    cfg
}

/// Next event of any kind, with a generous timeout.
fn recv_raw(worker: &WorkerProcess) -> WorkerEvent {
    worker
        .events()
        .recv_timeout(Duration::from_secs(15))
        .expect("timed out waiting for worker event")
}

/// Skips unrelated events, fails on `WorkerEvent::Error`, returns the first match.
fn recv_until(
    worker: &WorkerProcess,
    what: &str,
    mut predicate: impl FnMut(&WorkerEvent) -> bool,
) -> WorkerEvent {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "timed out waiting for {what}");
        match worker.events().recv_timeout(remaining) {
            Ok(WorkerEvent::Error {
                req_id,
                code,
                message,
            }) => panic!(
                "unexpected worker error while waiting for {what}: req_id={req_id:?} code={code} message={message}"
            ),
            Ok(event) if predicate(&event) => return event,
            Ok(_) => {}
            Err(err) => panic!("event channel ended while waiting for {what}: {err}"),
        }
    }
}

fn expect_error(worker: &WorkerProcess, expected_req: Option<u64>, expected_code: &str) {
    loop {
        match recv_raw(worker) {
            WorkerEvent::Error { req_id, code, .. } => {
                assert_eq!(req_id, expected_req);
                assert_eq!(code, expected_code);
                return;
            }
            event => {
                let is_noise = matches!(event, WorkerEvent::Log { .. });
                assert!(is_noise, "expected error `{expected_code}`, got {event:?}");
            }
        }
    }
}

fn expect_capabilities(worker: &WorkerProcess) {
    let event = recv_until(worker, "Capabilities", |event| {
        matches!(event, WorkerEvent::Capabilities { .. })
    });
    match event {
        WorkerEvent::Capabilities {
            backend,
            version,
            devices,
            supports_tensor_override,
            supports_kv_quant,
            supports_tools,
        } => {
            assert_eq!(backend, "mock");
            assert!(!version.is_empty());
            assert!(supports_tensor_override);
            assert!(supports_kv_quant);
            assert!(!supports_tools);
            assert!(devices.iter().any(|d| d.id == "CUDA0" && d.vram_total > 0));
            assert!(devices.iter().any(|d| d.id == "CPU" && d.vram_total == 0));
        }
        other => panic!("unexpected event: {other:?}"),
    }
}

fn wait_for_log(worker: &WorkerProcess, needle: &str) -> bool {
    let logs = worker.logs();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if logs.since(0).iter().any(|line| line.text.contains(needle)) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn probe_load_generate_and_stderr_capture_work_through_the_host() {
    fn assert_send<T: Send>() {}
    assert_send::<WorkerProcess>();

    let mut worker = WorkerProcess::spawn(spec(40, 5, 2)).expect("spawn worker-mock");
    assert_eq!(BackendDriver::id(&worker), "worker-mock");
    assert_eq!(worker.worker_pid(), Some(worker.pid()));

    // Startup stderr line is captured in the host ring.
    if !wait_for_log(&worker, "worker-mock") {
        panic!(
            "stderr startup line missing from LogBuffer: {:?}",
            worker.logs().snapshot()
        );
    }

    worker.send(UiCommand::Probe).unwrap();
    expect_capabilities(&worker);

    worker
        .send(UiCommand::LoadModel {
            req_id: 10,
            cfg: load_cfg(16),
        })
        .unwrap();
    let loaded = recv_until(&worker, "Loaded", |event| {
        matches!(event, WorkerEvent::Loaded { .. })
    });
    match loaded {
        WorkerEvent::Loaded {
            req_id,
            placement,
            load_ms,
        } => {
            assert_eq!(req_id, 10);
            assert_eq!(placement.offloaded_layers, 16);
            assert_eq!(placement.total_layers, 32);
            assert!(!placement.exact_from_backend);
            assert_eq!(placement.devices.len(), 2);
            assert!(
                load_ms > 0,
                "simulated 40 ms load should report load_ms > 0"
            );
        }
        other => panic!("unexpected event: {other:?}"),
    }

    // A second load lets us observe progress order without skipping events.
    worker
        .send(UiCommand::LoadModel {
            req_id: 11,
            cfg: load_cfg(32),
        })
        .unwrap();
    let mut last_progress = -1.0f32;
    let mut progress_events = 0u32;
    loop {
        match recv_raw(&worker) {
            WorkerEvent::LoadProgress {
                req_id,
                progress,
                stage,
            } => {
                assert_eq!(req_id, 11);
                assert!(progress >= last_progress, "progress must not go backwards");
                assert!((0.0..=1.0).contains(&progress));
                assert!(!stage.is_empty());
                last_progress = progress;
                progress_events += 1;
            }
            WorkerEvent::Loaded { req_id, .. } => {
                assert_eq!(req_id, 11);
                break;
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    }
    assert!(progress_events >= 2);
    assert_eq!(last_progress, 1.0);

    let sampling = SamplingParams {
        max_tokens: 5,
        ..SamplingParams::default()
    };
    worker
        .send(UiCommand::Generate {
            req_id: 20,
            prompt: "hello mock worker".into(),
            messages: None,
            tools: None,
            sampling,
        })
        .unwrap();

    let mut text = String::new();
    let mut tokens = 0u32;
    let stats = loop {
        match recv_raw(&worker) {
            WorkerEvent::Token {
                req_id,
                text: piece,
            } => {
                assert_eq!(req_id, 20);
                text.push_str(&piece);
                tokens += 1;
            }
            WorkerEvent::GenerationStats {
                req_id,
                prompt_tokens,
                prompt_ms,
                eval_tokens,
                eval_ms,
                kv_used_tokens,
                stop_reason,
            } => {
                break (
                    req_id,
                    prompt_tokens,
                    prompt_ms,
                    eval_tokens,
                    eval_ms,
                    kv_used_tokens,
                    stop_reason,
                );
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    };

    assert_eq!(tokens, 5);
    assert_eq!(text, "Mock response from worker-mock: no");
    assert_eq!(stats.0, 20);
    assert_eq!(stats.1, 3, "prompt word count");
    assert_eq!(stats.3, 5, "eval tokens");
    assert_eq!(stats.5, 8, "prompt + emitted tokens");
    assert_eq!(stats.6, "length");
    assert!(stats.2 > 0.0 && stats.4 > 0.0);

    worker.shutdown().unwrap();
    drop(worker);
}

#[test]
fn generate_before_load_is_rejected() {
    let mut worker = WorkerProcess::spawn(spec(10, 5, 2)).expect("spawn worker-mock");
    worker
        .send(UiCommand::Generate {
            req_id: 7,
            prompt: "too early".into(),
            messages: None,
            tools: None,
            sampling: SamplingParams::default(),
        })
        .unwrap();
    expect_error(&worker, Some(7), "not_loaded");
    worker.shutdown().unwrap();
    drop(worker);
}

#[test]
fn cancel_stop_sequences_and_unload_follow_the_protocol() {
    let mut worker = WorkerProcess::spawn(spec(10, 20, 15)).expect("spawn worker-mock");
    worker.send(UiCommand::Probe).unwrap();
    expect_capabilities(&worker);
    worker
        .send(UiCommand::LoadModel {
            req_id: 1,
            cfg: load_cfg(8),
        })
        .unwrap();
    recv_until(&worker, "Loaded", |event| {
        matches!(event, WorkerEvent::Loaded { .. })
    });

    // Cancel mid-generation: stop_reason must be "cancelled", well before max_tokens.
    let long_sampling = SamplingParams {
        max_tokens: 1000,
        ..SamplingParams::default()
    };
    worker
        .send(UiCommand::Generate {
            req_id: 2,
            prompt: "cancel me".into(),
            messages: None,
            tools: None,
            sampling: long_sampling,
        })
        .unwrap();
    recv_until(&worker, "first token", |event| {
        matches!(event, WorkerEvent::Token { req_id: 2, .. })
    });
    worker.send(UiCommand::Cancel { req_id: 2 }).unwrap();
    let (eval_tokens, stop_reason) = loop {
        match recv_raw(&worker) {
            WorkerEvent::Token { req_id, .. } => assert_eq!(req_id, 2),
            WorkerEvent::GenerationStats {
                req_id,
                eval_tokens,
                stop_reason,
                ..
            } => {
                assert_eq!(req_id, 2);
                break (eval_tokens, stop_reason);
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    };
    assert_eq!(stop_reason, "cancelled");
    assert!((1..1000).contains(&eval_tokens));

    // Cancel for an unknown req_id is a no-op; the next generation starts normally.
    worker.send(UiCommand::Cancel { req_id: 999 }).unwrap();
    let three = SamplingParams {
        max_tokens: 3,
        ..SamplingParams::default()
    };
    worker
        .send(UiCommand::Generate {
            req_id: 3,
            prompt: "after cancel".into(),
            messages: None,
            tools: None,
            sampling: three,
        })
        .unwrap();
    let mut second_tokens = 0u32;
    loop {
        match recv_raw(&worker) {
            WorkerEvent::Token { req_id, .. } => {
                assert_eq!(req_id, 3);
                second_tokens += 1;
            }
            WorkerEvent::GenerationStats {
                req_id,
                eval_tokens,
                stop_reason,
                ..
            } => {
                assert_eq!(req_id, 3);
                assert_eq!(eval_tokens, 3);
                assert_eq!(stop_reason, "length");
                break;
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    }
    assert_eq!(second_tokens, 3);

    // A stop sequence ends the stream early.
    let stop_sampling = SamplingParams {
        max_tokens: 20,
        stop: vec!["worker-mock:".into()],
        ..SamplingParams::default()
    };
    worker
        .send(UiCommand::Generate {
            req_id: 4,
            prompt: "stop early".into(),
            messages: None,
            tools: None,
            sampling: stop_sampling,
        })
        .unwrap();
    let mut stop_text = String::new();
    let mut stop_tokens = 0u32;
    loop {
        match recv_raw(&worker) {
            WorkerEvent::Token { req_id, text } => {
                assert_eq!(req_id, 4);
                stop_text.push_str(&text);
                stop_tokens += 1;
            }
            WorkerEvent::GenerationStats {
                req_id,
                eval_tokens,
                stop_reason,
                ..
            } => {
                assert_eq!(req_id, 4);
                assert_eq!(eval_tokens, 4);
                assert_eq!(stop_reason, "stop");
                break;
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => panic!("unexpected error: {req_id:?} {code} {message}"),
            _ => {}
        }
    }
    assert_eq!(stop_tokens, 4);
    assert_eq!(stop_text, "Mock response from worker-mock:");

    // Unload then generate -> not_loaded.
    worker.send(UiCommand::UnloadModel { req_id: 5 }).unwrap();
    recv_until(&worker, "Unloaded", |event| {
        matches!(event, WorkerEvent::Unloaded { req_id: 5 })
    });
    let one = SamplingParams {
        max_tokens: 1,
        ..SamplingParams::default()
    };
    worker
        .send(UiCommand::Generate {
            req_id: 6,
            prompt: "unloaded".into(),
            messages: None,
            tools: None,
            sampling: one,
        })
        .unwrap();
    expect_error(&worker, Some(6), "not_loaded");

    worker.shutdown().unwrap();
    drop(worker);
}

#[test]
fn malformed_json_gets_an_error_and_worker_still_answers_probe() {
    let mut child = Command::new(MOCK_BIN)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn worker-mock directly");
    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(stdin, "this is not json").unwrap();
        writeln!(stdin, "{{\"type\":\"probe\"}}").unwrap();
    } // closing stdin sends EOF; queued commands are still processed first

    let stdout = child.stdout.take().unwrap();
    let lines: Vec<String> = BufReader::new(stdout)
        .lines()
        .map(|line| line.unwrap())
        .collect();
    let status = child.wait().unwrap();
    assert!(status.success());
    assert_eq!(lines.len(), 2, "unexpected worker output: {lines:?}");

    let first: WorkerEvent = serde_json::from_str(&lines[0]).unwrap();
    assert!(matches!(
        first,
        WorkerEvent::Error {
            req_id: None,
            code,
            ..
        } if code == "bad_json"
    ));
    let second: WorkerEvent = serde_json::from_str(&lines[1]).unwrap();
    assert!(matches!(
        second,
        WorkerEvent::Capabilities { backend, .. } if backend == "mock"
    ));
}
