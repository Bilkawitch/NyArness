//! Synchronous driver abstraction implemented by sidecars, FFI backends and HTTP clients.

use crate::protocol::{UiCommand, WorkerEvent};
use crossbeam_channel::Receiver;

/// A backend the UI can talk to without knowing whether it is a child process,
/// an in-process FFI wrapper, or a remote HTTP API.
pub trait BackendDriver: Send {
    /// Stable driver/backend identifier, e.g. `"worker-mock"` or `"openai"`.
    fn id(&self) -> &str;

    /// Queue a command. Implementations should not block on the backend's inference loop.
    fn send(&mut self, cmd: UiCommand) -> anyhow::Result<()>;

    /// Stream of events produced by this driver. The channel closes when the backend is gone.
    fn events(&self) -> &Receiver<WorkerEvent>;

    /// OS process id for sidecar backends; `None` for in-process or remote backends.
    fn worker_pid(&self) -> Option<u32>;
}
