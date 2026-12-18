//! Shared contracts between the NyArness UI and every inference backend.
//!
//! Wire format is JSON Lines over stdin/stdout. See `docs/protocol.md`.

pub mod driver;
pub mod protocol;

pub use driver::BackendDriver;
pub use protocol::*;
