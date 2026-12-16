//! `hanzo-engine` standalone binary — thin wrapper over [`hanzo_cli::run_main`].

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    hanzo_cli::run_main().await
}
