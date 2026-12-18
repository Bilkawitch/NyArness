//! Sidecar process hosting for NyArness backends.
//!
//! [`WorkerProcess`] owns a child process, speaks JSON Lines over its stdin/stdout,
//! captures stderr in a bounded [`LogBuffer`], and guarantees the child does not outlive
//! the UI (Windows Job Object, Linux `PR_SET_PDEATHSIG`, plus drop-time kill fallback).

mod logs;
mod process;

pub use logs::{LogBuffer, LogLine};
pub use process::{WorkerProcess, WorkerSpec};
