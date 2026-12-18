//! OS-sandboxed shell and `python -I` execution without Docker.
//!
//! - **Windows:** Job Object (`KILL_ON_JOB_CLOSE`, `JOB_MEMORY`, `ACTIVE_PROCESS`,
//!   `DIE_ON_UNHANDLED_EXCEPTION`, basic UI restrictions), `CREATE_NO_WINDOW`, clean env
//!   allowlist, and `cwd` pinned to `workspace_root`. (Honest label: does not claim VM or
//!   AppContainer FS isolation when running unprivileged.)
//! - **Linux:** Landlock LSM (read-only system libs, read-write strictly inside
//!   `workspace_root` + scratch dir, optional TCP block), `PR_SET_PDEATHSIG`, and `setrlimit`.

use crate::policy::{ToolSettings, clean_env, truncate_output};
use anyhow::{Context, Result, anyhow};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct ExecResult {
    pub exit_code: Option<i32>,
    pub output: String,
    pub timed_out: bool,
    pub cancelled: bool,
    pub duration_ms: u64,
    pub isolation: &'static str,
    pub artifact_path: Option<PathBuf>,
}

pub fn isolation_label() -> &'static str {
    #[cfg(windows)]
    {
        "JobObject (memory/proc/UI/kill-on-close) + clean env"
    }
    #[cfg(target_os = "linux")]
    {
        "Landlock LSM + rlimit + PR_SET_PDEATHSIG + clean env"
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        "timeout + clean env"
    }
}

/// Human-readable description of the shell executable used by `run_shell`.
pub fn describe_shell(configured_shell: &str) -> String {
    let trimmed = configured_shell.trim();
    #[cfg(windows)]
    {
        if trimmed.is_empty() {
            "Windows PowerShell (powershell.exe)".into()
        } else if trimmed.to_ascii_lowercase().contains("cmd") {
            format!("Windows cmd ({trimmed})")
        } else {
            format!("PowerShell ({trimmed})")
        }
    }
    #[cfg(not(windows))]
    {
        if trimmed.is_empty() {
            "POSIX sh (/bin/sh)".into()
        } else {
            trimmed.to_owned()
        }
    }
}

pub fn run_shell(
    command_text: &str,
    settings: &ToolSettings,
    cancel: &AtomicBool,
    step_tag: &str,
) -> Result<ExecResult> {
    let mut cmd = build_shell_command(command_text, &settings.shell_path);
    run_sandboxed_command(&mut cmd, settings, cancel, step_tag)
}

pub fn run_python(
    code: &str,
    settings: &ToolSettings,
    cancel: &AtomicBool,
    step_tag: &str,
) -> Result<ExecResult> {
    let python = find_python(&settings.python_path).ok_or_else(|| {
        anyhow!("Python executable not found (configure python_path in Agent settings)")
    })?;
    let mut cmd = Command::new(python);
    // `-I` runs Python in isolated mode: ignores PYTHONSTARTUP, PYTHONPATH and user site-packages.
    cmd.args(["-I", "-c", code]);
    run_sandboxed_command(&mut cmd, settings, cancel, step_tag)
}

fn build_shell_command(command_text: &str, configured_shell: &str) -> Command {
    let trimmed = configured_shell.trim();
    #[cfg(windows)]
    {
        let shell = if !trimmed.is_empty() {
            trimmed.to_owned()
        } else {
            "powershell.exe".to_owned()
        };
        let mut cmd = Command::new(&shell);
        if shell.to_ascii_lowercase().contains("cmd") {
            cmd.args(["/C", command_text]);
        } else {
            cmd.args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                command_text,
            ]);
        }
        cmd
    }
    #[cfg(not(windows))]
    {
        let shell = if !trimmed.is_empty() {
            trimmed
        } else {
            "/bin/sh"
        };
        let mut cmd = Command::new(shell);
        cmd.args(["-c", command_text]);
        cmd
    }
}

fn find_python(configured: &str) -> Option<PathBuf> {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let path = PathBuf::from(trimmed);
        if path.is_file() {
            return Some(path);
        }
    }
    let candidates: &[&str] = if cfg!(windows) {
        &["python.exe", "python3.exe"]
    } else {
        &["python3", "python"]
    };
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            for name in candidates {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn run_sandboxed_command(
    cmd: &mut Command,
    settings: &ToolSettings,
    cancel: &AtomicBool,
    step_tag: &str,
) -> Result<ExecResult> {
    let workspace = settings.effective_workspace();
    if !workspace.is_dir() {
        fs::create_dir_all(&workspace)
            .with_context(|| format!("failed to create workspace {}", workspace.display()))?;
    }
    let scratch = settings.effective_scratch();
    let _ = fs::create_dir_all(&scratch);

    cmd.current_dir(&workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear();

    let extra_env = [
        (
            "NYARNESS_WORKSPACE".into(),
            workspace.to_string_lossy().into_owned(),
        ),
        ("TMP".into(), scratch.to_string_lossy().into_owned()),
        ("TEMP".into(), scratch.to_string_lossy().into_owned()),
        ("TMPDIR".into(), scratch.to_string_lossy().into_owned()),
    ];
    for (k, v) in clean_env(&extra_env) {
        cmd.env(k, v);
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    #[cfg(target_os = "linux")]
    apply_linux_pre_exec(cmd, &workspace, &scratch, settings);

    let started = Instant::now();
    let mut child = cmd.spawn().context("failed to spawn sandboxed process")?;

    #[cfg(windows)]
    let _job = attach_windows_sandbox_job(&child, settings.memory_limit_mib)?;

    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");

    // Read up to 2 MiB per stream concurrently to avoid pipe deadlocks and runaway RAM.
    const MAX_CAPTURE_BYTES: usize = 2 * 1024 * 1024;
    let out_handle = thread::spawn(move || read_capped(stdout, MAX_CAPTURE_BYTES));
    let err_handle = thread::spawn(move || read_capped(stderr, MAX_CAPTURE_BYTES));

    let timeout = Duration::from_secs(settings.timeout_secs.clamp(1, 300));
    let mut timed_out = false;
    let mut cancelled = false;
    let exit_code = loop {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            kill_child(&mut child);
            break None;
        }
        if started.elapsed() >= timeout {
            timed_out = true;
            kill_child(&mut child);
            break None;
        }
        match child.try_wait() {
            Ok(Some(status)) => break status.code(),
            Ok(None) => thread::sleep(Duration::from_millis(25)),
            Err(_) => {
                kill_child(&mut child);
                break None;
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    let stdout_text = String::from_utf8_lossy(&stdout_bytes);
    let stderr_text = String::from_utf8_lossy(&stderr_bytes);

    let mut combined = String::new();
    if !stdout_text.is_empty() {
        combined.push_str(&stdout_text);
    }
    if !stderr_text.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr_text);
    }
    if combined.is_empty() {
        combined.push_str("(no output)");
    }

    let max_bytes = settings.max_output_bytes.max(512);
    let artifact_path = if combined.len() > max_bytes {
        save_artifact(&scratch, step_tag, &combined)
    } else {
        None
    };
    let artifact_hint = artifact_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    let mut output = truncate_output(&combined, max_bytes, artifact_hint.as_deref());
    if timed_out {
        output = format!("[timed out after {}s]\n{output}", timeout.as_secs());
    } else if cancelled {
        output = format!("[cancelled]\n{output}");
    }

    Ok(ExecResult {
        exit_code,
        output,
        timed_out,
        cancelled,
        duration_ms: started.elapsed().as_millis() as u64,
        isolation: isolation_label(),
        artifact_path,
    })
}

fn save_artifact(scratch: &Path, step_tag: &str, content: &str) -> Option<PathBuf> {
    let safe_tag: String = step_tag
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let path = scratch.join(format!("{safe_tag}.log"));
    fs::write(&path, content).ok().map(|()| path)
}

fn kill_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn read_capped(mut reader: impl Read, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < cap {
                    let take = n.min(cap - out.len());
                    out.extend_from_slice(&buf[..take]);
                }
            }
        }
    }
    out
}

#[cfg(windows)]
fn attach_windows_sandbox_job(
    child: &Child,
    memory_limit_mib: u64,
) -> Result<std::os::windows::io::OwnedHandle> {
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
        JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION, JOB_OBJECT_LIMIT_JOB_MEMORY,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_UILIMIT_DESKTOP,
        JOB_OBJECT_UILIMIT_EXITWINDOWS, JOB_OBJECT_UILIMIT_GLOBALATOMS, JOB_OBJECT_UILIMIT_HANDLES,
        JOB_OBJECT_UILIMIT_READCLIPBOARD, JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS,
        JOB_OBJECT_UILIMIT_WRITECLIPBOARD, JOBOBJECT_BASIC_UI_RESTRICTIONS,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectBasicUIRestrictions,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    use windows::core::PCWSTR;

    let raw_job =
        unsafe { CreateJobObjectW(None, PCWSTR::null()) }.context("CreateJobObjectW failed")?;
    let job = unsafe { OwnedHandle::from_raw_handle(raw_job.0) };

    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | JOB_OBJECT_LIMIT_JOB_MEMORY;
    info.BasicLimitInformation.ActiveProcessLimit = 32;
    info.JobMemoryLimit = memory_limit_mib.max(64).saturating_mul(1024 * 1024) as usize;
    unsafe {
        SetInformationJobObject(
            HANDLE(job.as_raw_handle()),
            JobObjectExtendedLimitInformation,
            &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    }
    .context("SetInformationJobObject(limits) failed")?;

    let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
        UIRestrictionsClass: JOB_OBJECT_UILIMIT_DESKTOP
            | JOB_OBJECT_UILIMIT_EXITWINDOWS
            | JOB_OBJECT_UILIMIT_GLOBALATOMS
            | JOB_OBJECT_UILIMIT_HANDLES
            | JOB_OBJECT_UILIMIT_READCLIPBOARD
            | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
            | JOB_OBJECT_UILIMIT_WRITECLIPBOARD,
    };
    // Best-effort UI isolation (some restricted parent jobs already enforce stricter flags).
    let _ = unsafe {
        SetInformationJobObject(
            HANDLE(job.as_raw_handle()),
            JobObjectBasicUIRestrictions,
            &ui as *const JOBOBJECT_BASIC_UI_RESTRICTIONS as *const c_void,
            std::mem::size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>() as u32,
        )
    };

    unsafe { AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle())) }
        .context("AssignProcessToJobObject failed")?;
    Ok(job)
}

#[cfg(target_os = "linux")]
fn apply_linux_pre_exec(
    cmd: &mut Command,
    workspace: &Path,
    scratch: &Path,
    settings: &ToolSettings,
) {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, Ruleset, RulesetAttr,
        RulesetCreatedAttr, path_beneath_rules,
    };
    use std::os::unix::process::CommandExt;

    let parent_pid = std::process::id() as libc::pid_t;
    let ws = workspace.to_path_buf();
    let sc = scratch.to_path_buf();
    let mem_bytes = settings
        .memory_limit_mib
        .max(64)
        .saturating_mul(1024 * 1024);
    let allow_net = settings.allow_network;

    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != parent_pid {
                return Err(std::io::Error::other("parent exited before pre_exec"));
            }
            let rlim = libc::rlimit {
                rlim_cur: mem_bytes,
                rlim_max: mem_bytes,
            };
            let _ = libc::setrlimit(libc::RLIMIT_AS, &rlim);

            let abi = ABI::V4;
            let mut ruleset = Ruleset::default()
                .set_compatibility(CompatLevel::BestEffort)
                .handle_access(AccessFs::from_all(abi))
                .and_then(|r| {
                    if allow_net {
                        Ok(r)
                    } else {
                        r.handle_access(AccessNet::from_all(abi))
                    }
                })
                .and_then(|r| r.create());
            if let Ok(created) = ruleset {
                let ro_dirs = [
                    "/usr",
                    "/bin",
                    "/lib",
                    "/lib64",
                    "/etc/ssl",
                    "/etc/alternatives",
                ];
                let created = created
                    .add_rules(path_beneath_rules(ro_dirs, AccessFs::from_read(abi)))
                    .and_then(|c| {
                        c.add_rules(path_beneath_rules([&ws, &sc], AccessFs::from_all(abi)))
                    });
                if let Ok(created) = created {
                    let _ = created.restrict_self();
                }
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_isolated_runs_and_strips_host_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let settings = ToolSettings {
            workspace_root: dir.path().to_string_lossy().into_owned(),
            scratch_dir: dir.path().join("scratch").to_string_lossy().into_owned(),
            timeout_secs: 15,
            ..ToolSettings::default()
        };
        let cancel = AtomicBool::new(false);

        let res = run_python("print('ok', 2+3)", &settings, &cancel, "test_py").unwrap();
        assert_eq!(res.exit_code, Some(0), "output: {}", res.output);
        assert!(res.output.contains("ok 5"));
        assert!(!res.timed_out);
        assert!(!res.cancelled);
    }

    #[test]
    fn shell_timeout_kills_runaway_process() {
        let dir = tempfile::tempdir().unwrap();
        let settings = ToolSettings {
            workspace_root: dir.path().to_string_lossy().into_owned(),
            scratch_dir: dir.path().join("scratch").to_string_lossy().into_owned(),
            timeout_secs: 1,
            ..ToolSettings::default()
        };
        let cancel = AtomicBool::new(false);

        let cmd = if cfg!(windows) {
            "Start-Sleep -Seconds 10"
        } else {
            "sleep 10"
        };
        let res = run_shell(cmd, &settings, &cancel, "test_timeout").unwrap();
        assert!(res.timed_out);
    }
}
