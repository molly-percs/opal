//! Opal IPC: the daemon's local named pipe, and the `opal-mcp` stdio bridge that lets T3 Code agents drive it.

pub mod mcp_stdio;
pub mod pipe;

pub use mcp_stdio::McpServer;
pub use pipe::{ANSWER_CANCELLED, BUSY, DaemonHandler, NOT_RUNNING, PipeClient, PipeServer};
