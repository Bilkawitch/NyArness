use crate::logs::LogBuffer;
use anyhow::{Context, Result, anyhow};
use core_ipc::{BackendDriver, UiCommand, WorkerEvent};
use crossbeam_channel::{Receiver, Sender, TrySendError, bounded};
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// How long [`WorkerProcess`] waits for a graceful exit on drop before force-killing.
const DROP_GRACE: Duration = Duration::from_millis(300);

/// Hard cap on one protocol JSON line read from worker stdout (protects against runaway RAM
/// if a misbehaving binary writes bytes without a newline).
const MAX_PROTOCOL_LINE_BYTES: usize = 8 * 1024 * 1024;

/// Bounded command queue so a wedged worker cannot accumulate commands indefinitely.
const COMMAND_QUEUE_CAPACITY: usize = 256;

/// Bounded event queue so a fast worker cannot exhaust RAM while the UI is minimized/paused.
const EVENT_QUEUE_CAPACITY: usize = 4096;

/// Description of a sidecar worker executable.
#[derive(Debug, Clone)]
pub struct WorkerSpec {
    pub id: String,
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub cwd: Option<PathBuf>,
    pub envs: Vec<(OsString, OsString)>,
    pub log_capacity: usize,
}

impl WorkerSpec {
    pub fn new(id: impl Into<String>, program: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            program: program.into(),
            args: Vec::new(),
            cwd: None,
            envs: Vec::new(),
            log_capacity: 512,
        }
    }

    pub fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    pub fn cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    pub fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.envs.push((key.into(), value.into()));
        self
    }

    pub fn log_capacity(mut self, capacity: usize) -> Self {
        self.log_capacity = capacity;
        self
    }
}

/// A spawned JSON-lines sidecar with stdin writer, stdout reader, stderr log ring and
/// parent-death protection (Windows Job Object / Linux `PR_SET_PDEATHSIG`).
///
/// Dropping the value asks the worker to shut down, waits briefly and then kills it on a
/// background reaper thread so dropping on the UI thread does not stall rendering.
pub struct WorkerProcess {
    id: String,
    pid: u32,
    logs: LogBuffer,
    events: Receiver<WorkerEvent>,
    closing: Arc<AtomicBool>,
    child: Option<Child>,
    cmd_tx: Option<Sender<UiCommand>>,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
    stderr: Option<JoinHandle<()>>,
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
}

impl WorkerProcess {
    /// Spawns the worker and starts its three background threads. The worker is expected
    /// to speak JSON Lines on stdout and keep all native logs on stderr.
    ///
    /// # Platform warnings
    /// - **Linux (`PR_SET_PDEATHSIG`):** the kernel delivers `SIGTERM` when the **calling
    ///   thread** exits, not only when the whole process exits. Always call `spawn` from
    ///   the main thread or a long-lived orchestrator thread — never from a short-lived
    ///   background thread, or the worker will be terminated as soon as that thread returns.
    /// - **Windows (Job Object):** nested Job Objects work on standard Windows 10/11, but
    ///   older or restricted parent job configurations can reject `AssignProcessToJobObject`,
    ///   in which case `spawn` returns an error rather than running without zombie protection.
    pub fn spawn(spec: WorkerSpec) -> Result<Self> {
        let id = spec.id.clone();
        let mut command = Command::new(&spec.program);
        command
            .args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(cwd) = &spec.cwd {
            command.current_dir(cwd);
        }
        for (key, value) in &spec.envs {
            command.env(key, value);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW: a GUI app spawning console sidecars must not flash windows.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            let parent_pid = std::process::id() as libc::pid_t;
            // SAFETY: the closure only calls async-signal-safe libc functions.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    // Close the race where the parent died before prctl took effect.
                    if libc::getppid() != parent_pid {
                        return Err(std::io::Error::other(
                            "parent exited before PR_SET_PDEATHSIG was installed",
                        ));
                    }
                    Ok(())
                });
            }
        }

        let child = command.spawn().with_context(|| {
            format!("failed to spawn worker `{id}` ({})", spec.program.display())
        })?;
        let mut child = ChildGuard::new(child);

        #[cfg(windows)]
        let job = attach_to_kill_on_close_job(&child)?;

        let pid = child.id();
        let stdin = child.stdin.take().expect("piped worker stdin must exist");
        let stdout = child.stdout.take().expect("piped worker stdout must exist");
        let stderr = child.stderr.take().expect("piped worker stderr must exist");

        let (cmd_tx, cmd_rx) = bounded::<UiCommand>(COMMAND_QUEUE_CAPACITY);
        let (ev_tx, ev_rx) = bounded::<WorkerEvent>(EVENT_QUEUE_CAPACITY);
        let logs = LogBuffer::new(spec.log_capacity);
        let closing = Arc::new(AtomicBool::new(false));

        // stdin: UI command -> JSON line -> child stdin. Owning the writer thread means
        // a stuck worker can never block the UI thread inside `send`.
        let writer_closing = Arc::clone(&closing);
        let writer_events = ev_tx.clone();
        let writer_id = id.clone();
        let writer = thread::Builder::new()
            .name(format!("{id}-stdin"))
            .spawn(move || {
                let mut stdin = stdin;
                for cmd in cmd_rx {
                    let mut line = match serde_json::to_vec(&cmd) {
                        Ok(line) => line,
                        Err(err) => {
                            let _ = writer_events.send(WorkerEvent::Error {
                                req_id: None,
                                code: "encode_command".into(),
                                message: err.to_string(),
                            });
                            break;
                        }
                    };
                    line.push(b'\n');
                    if let Err(err) = stdin.write_all(&line).and_then(|_| stdin.flush()) {
                        if !writer_closing.load(Ordering::Relaxed) {
                            let _ = writer_events.send(WorkerEvent::Error {
                                req_id: None,
                                code: "stdin_write".into(),
                                message: format!(
                                    "failed to write command to worker `{writer_id}`: {err}"
                                ),
                            });
                        }
                        break;
                    }
                }
                // Dropping stdin sends EOF to the worker.
            })
            .with_context(|| format!("failed to spawn stdin thread for worker `{id}`"))?;

        // stdout: protocol only. Every line must be a WorkerEvent; anything else is
        // reported as an Error event instead of being silently discarded.
        let reader_closing = Arc::clone(&closing);
        let reader_events = ev_tx.clone();
        let reader_logs = logs.clone();
        let reader_id = id.clone();
        let reader = thread::Builder::new()
            .name(format!("{id}-stdout"))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut buf = Vec::new();
                loop {
                    match read_line_limited(&mut reader, &mut buf, MAX_PROTOCOL_LINE_BYTES) {
                        Ok(ReadLine::Eof) => break,
                        Ok(ReadLine::TooLong) => {
                            let message = format!(
                                "worker `{reader_id}` stdout line exceeded {MAX_PROTOCOL_LINE_BYTES} bytes"
                            );
                            reader_logs.push("host", message.clone());
                            if reader_events
                                .send(WorkerEvent::Error {
                                    req_id: None,
                                    code: "bad_worker_output".into(),
                                    message,
                                })
                                .is_err()
                            {
                                break;
                            }
                            continue;
                        }
                        Ok(ReadLine::Line) => {}
                        Err(err) => {
                            if !reader_closing.load(Ordering::Relaxed) {
                                let message =
                                    format!("failed to read stdout of worker `{reader_id}`: {err}");
                                reader_logs.push("host", message.clone());
                                let _ = reader_events.send(WorkerEvent::Error {
                                    req_id: None,
                                    code: "stdout_read".into(),
                                    message,
                                });
                            }
                            break;
                        }
                    }
                    let Ok(line) = std::str::from_utf8(&buf) else {
                        let message = format!(
                            "worker `{reader_id}` wrote non-UTF-8 bytes to protocol stdout"
                        );
                        reader_logs.push("host", message.clone());
                        if reader_events
                            .send(WorkerEvent::Error {
                                req_id: None,
                                code: "bad_worker_output".into(),
                                message,
                            })
                            .is_err()
                        {
                            break;
                        }
                        continue;
                    };
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<WorkerEvent>(line) {
                        Ok(event) => {
                            if reader_events.send(event).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let preview: String = line.chars().take(240).collect();
                            let message = format!(
                                "worker `{reader_id}` stdout is not a JSON-lines WorkerEvent \
                                 ({err}): {preview}"
                            );
                            reader_logs.push("host", message.clone());
                            if reader_events
                                .send(WorkerEvent::Error {
                                    req_id: None,
                                    code: "bad_worker_output".into(),
                                    message,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                }
                if !reader_closing.load(Ordering::Relaxed) {
                    let message = format!(
                        "worker `{reader_id}` closed stdout unexpectedly (process exited?)"
                    );
                    reader_logs.push("host", message.clone());
                    let _ = reader_events.send(WorkerEvent::Error {
                        req_id: None,
                        code: "worker_exited".into(),
                        message,
                    });
                }
            })
            .with_context(|| format!("failed to spawn stdout thread for worker `{id}`"))?;

        // stderr: native logs and crash traces go into the bounded ring, never stdout.
        let stderr_logs = logs.clone();
        let stderr_id = id.clone();
        let stderr_handle = thread::Builder::new()
            .name(format!("{id}-stderr"))
            .spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines() {
                    match line {
                        Ok(line) => {
                            if !line.trim().is_empty() {
                                stderr_logs.push("stderr", line);
                            }
                        }
                        Err(err) => {
                            stderr_logs.push(
                                "host",
                                format!("failed to read stderr of worker `{stderr_id}`: {err}"),
                            );
                            break;
                        }
                    }
                }
            })
            .with_context(|| format!("failed to spawn stderr thread for worker `{id}`"))?;

        // Only the worker threads keep event senders alive now.
        drop(ev_tx);
        let child = child.disarm();

        Ok(Self {
            id,
            pid,
            logs,
            events: ev_rx,
            closing,
            child: Some(child),
            cmd_tx: Some(cmd_tx),
            writer: Some(writer),
            reader: Some(reader),
            stderr: Some(stderr_handle),
            #[cfg(windows)]
            job: Some(job),
        })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Handle to the stderr/host log ring; cheap to clone.
    pub fn logs(&self) -> LogBuffer {
        self.logs.clone()
    }

    /// Ask the worker to exit normally via `UiCommand::Shutdown`.
    pub fn shutdown(&mut self) -> Result<()> {
        self.send(UiCommand::Shutdown)
    }

    /// Forcefully terminate the worker. Safe to call if it already exited.
    pub fn kill(&mut self) -> Result<()> {
        self.closing.store(true, Ordering::Relaxed);
        let Some(child) = self.child.as_mut() else {
            return Ok(());
        };
        if child.try_wait()?.is_some() {
            return Ok(());
        }
        match child.kill() {
            Ok(()) => {
                let _ = child.wait();
                Ok(())
            }
            Err(err) => {
                if child.try_wait().ok().flatten().is_some() {
                    Ok(())
                } else {
                    Err(err).with_context(|| format!("failed to kill worker `{}`", self.id))
                }
            }
        }
    }
}

impl BackendDriver for WorkerProcess {
    fn id(&self) -> &str {
        &self.id
    }

    fn send(&mut self, cmd: UiCommand) -> Result<()> {
        cmd.validate()
            .map_err(|msg| anyhow!("invalid command for worker `{}`: {msg}", self.id))?;
        if matches!(cmd, UiCommand::Shutdown) {
            self.closing.store(true, Ordering::Relaxed);
        }
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| anyhow!("worker `{}` command channel is closed", self.id))?;
        match tx.try_send(cmd) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => Err(anyhow!(
                "worker `{}` command queue is full ({COMMAND_QUEUE_CAPACITY})",
                self.id
            )),
            Err(TrySendError::Disconnected(_)) => {
                Err(anyhow!("worker `{}` command channel is closed", self.id))
            }
        }
    }

    fn events(&self) -> &Receiver<WorkerEvent> {
        &self.events
    }

    fn worker_pid(&self) -> Option<u32> {
        Some(self.pid)
    }
}

fn reap_worker(
    mut child: Child,
    cmd_tx: Option<Sender<UiCommand>>,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
    stderr: Option<JoinHandle<()>>,
    #[cfg(windows)] _job: Option<std::os::windows::io::OwnedHandle>,
) {
    if child.try_wait().ok().flatten().is_none() {
        // Give the worker a short chance to unload VRAM gracefully, then kill it.
        if let Some(tx) = &cmd_tx {
            let _ = tx.try_send(UiCommand::Shutdown);
        }
        let deadline = Instant::now() + DROP_GRACE;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(10));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
            }
        }
    }
    // Closing `cmd_tx` lets the stdin writer exit cleanly; reader/stderr observe pipe EOF.
    drop(cmd_tx);
    if let Some(handle) = writer {
        let _ = handle.join();
    }
    if let Some(handle) = reader {
        let _ = handle.join();
    }
    if let Some(handle) = stderr {
        let _ = handle.join();
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Relaxed);
        let Some(child) = self.child.take() else {
            return;
        };
        let cmd_tx = self.cmd_tx.take();
        let writer = self.writer.take();
        let reader = self.reader.take();
        let stderr = self.stderr.take();
        #[cfg(windows)]
        let job = self.job.take();

        // Reap off the caller's thread so dropping a hung worker on the UI thread never
        // freezes rendering for DROP_GRACE. If spawning the reaper thread fails, the closure
        // is dropped immediately, closing `cmd_tx` and the Windows Job Object (`KILL_ON_JOB_CLOSE`).
        let _ = thread::Builder::new()
            .name(format!("{}-reap", self.id))
            .spawn(move || {
                reap_worker(
                    child,
                    cmd_tx,
                    writer,
                    reader,
                    stderr,
                    #[cfg(windows)]
                    job,
                );
            });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadLine {
    Eof,
    Line,
    TooLong,
}

/// Reads bytes up to `\n` into `buf` without exceeding `max_bytes`.
/// When a line exceeds `max_bytes`, the remainder of that line is discarded without
/// buffering so the reader stays bounded and aligned on the next line.
fn read_line_limited<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<ReadLine> {
    buf.clear();
    let mut too_long = false;
    loop {
        let available = match reader.fill_buf() {
            Ok([]) => {
                return Ok(if too_long {
                    ReadLine::TooLong
                } else if buf.is_empty() {
                    ReadLine::Eof
                } else {
                    ReadLine::Line
                });
            }
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };

        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let chunk = &available[..=pos];
            if !too_long {
                if buf.len().saturating_add(chunk.len()) <= max_bytes {
                    buf.extend_from_slice(chunk);
                } else {
                    too_long = true;
                    buf.clear();
                }
            }
            let consumed = pos + 1;
            reader.consume(consumed);
            return Ok(if too_long {
                ReadLine::TooLong
            } else {
                ReadLine::Line
            });
        }

        let len = available.len();
        if !too_long {
            if buf.len().saturating_add(len) <= max_bytes {
                buf.extend_from_slice(available);
            } else {
                too_long = true;
                buf.clear();
            }
        }
        reader.consume(len);
    }
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn disarm(mut self) -> Child {
        self.0
            .take()
            .expect("child guard must still hold the child")
    }
}

impl std::ops::Deref for ChildGuard {
    type Target = Child;

    fn deref(&self) -> &Self::Target {
        self.0
            .as_ref()
            .expect("child guard must still hold the child")
    }
}

impl std::ops::DerefMut for ChildGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
            .as_mut()
            .expect("child guard must still hold the child")
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(windows)]
fn attach_to_kill_on_close_job(child: &Child) -> Result<std::os::windows::io::OwnedHandle> {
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
    // Wrap immediately so every later error path closes the job handle.
    // SAFETY: raw_job is a valid, owned kernel handle returned by CreateJobObjectW.
    let job = unsafe { OwnedHandle::from_raw_handle(raw_job.0) };

    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: `info` is valid for the duration of the call and matches the class size.
    unsafe {
        SetInformationJobObject(
            HANDLE(job.as_raw_handle()),
            JobObjectExtendedLimitInformation,
            &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    }
    .context("SetInformationJobObject(KILL_ON_JOB_CLOSE) failed")?;

    // SAFETY: both handles are valid; the job handle is owned by `job`.
    unsafe { AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle())) }
        .context(
            "AssignProcessToJobObject failed (nested job objects may be restricted in this environment)",
        )?;

    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn read_line_limited_caps_oversized_lines_and_resumes_on_next_line() {
        let data = b"ok\nthis line is way too long for the cap\nnext";
        let mut reader = BufReader::with_capacity(4, Cursor::new(data.as_slice()));
        let mut buf = Vec::new();

        assert_eq!(
            read_line_limited(&mut reader, &mut buf, 10).unwrap(),
            ReadLine::Line
        );
        assert_eq!(buf, b"ok\n");

        assert_eq!(
            read_line_limited(&mut reader, &mut buf, 10).unwrap(),
            ReadLine::TooLong
        );
        assert!(buf.is_empty());

        assert_eq!(
            read_line_limited(&mut reader, &mut buf, 10).unwrap(),
            ReadLine::Line
        );
        assert_eq!(buf, b"next");

        assert_eq!(
            read_line_limited(&mut reader, &mut buf, 10).unwrap(),
            ReadLine::Eof
        );
    }
}
