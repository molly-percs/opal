//! `opal-mcp`: MCP stdio server for T3 Code. Register it as a stdio MCP server; it needs the Opal app running.

use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // stdout carries the protocol, so logs go to stderr.
    tracing_subscriber::fmt().with_writer(std::io::stderr).with_env_filter(EnvFilter::from_default_env()).init();
    opal_mcp::McpServer::new(opal_core::PIPE_NAME).run_stdio().await
}
