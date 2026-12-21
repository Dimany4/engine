//! In-process embedding API for hosting `hanzo-engine` directly inside another
//! Rust process (such as `hanzod`), sharing the exact CLI argument parser, TOML
//! `from-config` loader, `[kai]` in-process decision runtime, and `axum` router.

use std::ffi::OsString;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use axum::Router;
use clap::Parser;
use hanzo_server_core::types::SharedState;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::args::{resolve_model_type, Cli, Command};
use crate::commands::advertise::Advertiser;
use crate::commands::config::start_serve_config;
use crate::commands::serve::{shutdown_signal, start_server};
use crate::config::{load_cli_config, CliConfig};

/// Canonical engine version string matching `hanzo-engine --version`.
pub fn version() -> &'static str {
    concat!(
        "hanzo ",
        env!("HANZO_ENGINE_VERSION"),
        " (",
        env!("HANZO_ENGINE_COMMIT"),
        ")"
    )
}

/// Live handle to an in-process `hanzo-engine` HTTP server running on the
/// caller's Tokio runtime.
///
/// Dropping this handle triggers graceful shutdown of the bound listener so
/// sockets and GPU weights are never leaked on unload or reload.
pub struct EmbeddedServerHandle {
    host: String,
    port: u16,
    hanzo: SharedState,
    kai_models: Vec<String>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<Result<()>>>,
}

impl EmbeddedServerHandle {
    pub(crate) fn spawn(
        host: String,
        listener: TcpListener,
        app: Router,
        hanzo: SharedState,
        kai_models: Vec<String>,
        advertiser: Option<Arc<Advertiser>>,
    ) -> Result<Self> {
        let port = listener.local_addr()?.port();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let result = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
            if let Some(adv) = advertiser {
                adv.shutdown();
            }
            result.map_err(anyhow::Error::from)
        });
        Ok(Self {
            host,
            port,
            hanzo,
            kai_models,
            shutdown_tx: Some(shutdown_tx),
            task: Some(task),
        })
    }

    /// Configured bind host (e.g. `127.0.0.1` or `0.0.0.0`).
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Actual bound TCP port (resolves port `0` to the OS-assigned port).
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Direct reference to the in-process `Hanzo` engine state.
    pub fn hanzo(&self) -> &SharedState {
        &self.hanzo
    }

    /// Live loaded model IDs directly from in-process engine state, including
    /// any co-hosted `[kai]` decision models.
    pub fn models(&self) -> Vec<String> {
        let mut models = self.hanzo.list_models().unwrap_or_default();
        for id in &self.kai_models {
            if !models.contains(id) {
                models.push(id.clone());
            }
        }
        models
    }

    /// Active default model ID reported by the in-process engine.
    pub fn default_model_id(&self) -> Option<String> {
        self.hanzo
            .get_default_model_id()
            .ok()
            .flatten()
            .or_else(|| self.models().into_iter().next())
    }

    /// Returns `true` once the background HTTP server task has exited.
    pub fn is_finished(&self) -> bool {
        self.task.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Signals the embedded HTTP server to shut down gracefully without waiting.
    pub fn trigger_shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }

    /// Gracefully stops the embedded HTTP server and awaits task completion so
    /// the TCP listener closes and model weights are dropped cleanly.
    pub async fn stop(mut self) -> Result<()> {
        self.trigger_shutdown();
        if let Some(task) = self.task.take() {
            match task.await {
                Ok(res) => res?,
                Err(join_err) if join_err.is_cancelled() => {}
                Err(join_err) => return Err(join_err.into()),
            }
        }
        Ok(())
    }

    /// Awaits either server exit or an OS shutdown signal (`SIGINT` / `SIGTERM`),
    /// then drains gracefully. Used by the standalone `hanzo-engine` binary.
    ///
    /// The drain is bounded by `HANZO_SHUTDOWN_DEADLINE_MS` (default 30000). When it
    /// passes, or a second signal arrives, the engines are asked to cancel their sequences
    /// and given `HANZO_SHUTDOWN_GRACE_MS` (default 5000) to finish; the process then exits
    /// with status 1 if the server still has not stopped.
    pub async fn wait_for_signal(mut self) -> Result<()> {
        let Some(mut task) = self.task.take() else {
            return Ok(());
        };
        tokio::select! {
            res = &mut task => join_result(res),
            _ = shutdown_signal() => {
                self.trigger_shutdown();
                let hanzo = self.hanzo.clone();
                let outcome = drain(
                    &mut task,
                    shutdown_signal(),
                    env_millis("HANZO_SHUTDOWN_DEADLINE_MS", DEFAULT_DRAIN_DEADLINE),
                    env_millis("HANZO_SHUTDOWN_GRACE_MS", DEFAULT_ENGINE_GRACE),
                    move || hanzo.cancel_all_sequences(),
                )
                .await;
                match outcome {
                    Drain::Clean(res) => res,
                    Drain::Cancelled(res) => {
                        tracing::warn!("shutdown drain did not finish in time; engine sequences were cancelled");
                        res
                    }
                    Drain::Abandoned => {
                        tracing::error!("shutdown drain did not finish after cancelling engine sequences; exiting");
                        std::process::exit(1);
                    }
                }
            }
        }
    }
}

const DEFAULT_DRAIN_DEADLINE: Duration = Duration::from_secs(30);
const DEFAULT_ENGINE_GRACE: Duration = Duration::from_secs(5);

fn env_millis(name: &str, default: Duration) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(default, Duration::from_millis)
}

fn join_result(res: std::result::Result<Result<()>, tokio::task::JoinError>) -> Result<()> {
    match res {
        Ok(inner) => inner,
        Err(join_err) if join_err.is_cancelled() => Ok(()),
        Err(join_err) => Err(join_err.into()),
    }
}

/// How a bounded drain ended.
enum Drain {
    /// The server stopped within the deadline.
    Clean(Result<()>),
    /// The server stopped only after the engines were told to cancel their sequences.
    Cancelled(Result<()>),
    /// The server was still running after the engines were told to cancel.
    Abandoned,
}

/// Wait for `task` to finish. If it has not by `deadline`, or `second_signal` resolves first,
/// call `cancel` once and wait up to `grace` more.
async fn drain<S, C>(
    task: &mut JoinHandle<Result<()>>,
    second_signal: S,
    deadline: Duration,
    grace: Duration,
    cancel: C,
) -> Drain
where
    S: Future<Output = ()>,
    C: FnOnce(),
{
    tokio::select! {
        res = &mut *task => return Drain::Clean(join_result(res)),
        _ = tokio::time::sleep(deadline) => {}
        _ = second_signal => {}
    }
    cancel();
    tokio::select! {
        res = &mut *task => Drain::Cancelled(join_result(res)),
        _ = tokio::time::sleep(grace) => Drain::Abandoned,
    }
}

#[cfg(test)]
mod drain_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    const LONG: Duration = Duration::from_secs(600);

    fn never() -> JoinHandle<Result<()>> {
        tokio::spawn(std::future::pending())
    }

    #[tokio::test]
    async fn drain_returns_promptly_with_nothing_in_flight() {
        let mut task = tokio::spawn(async { Ok(()) });
        let start = Instant::now();
        let out = drain(&mut task, std::future::pending(), LONG, LONG, || {
            panic!("nothing to cancel")
        })
        .await;
        assert!(matches!(out, Drain::Clean(Ok(()))));
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn stuck_request_is_forced_within_deadline_plus_grace() {
        let mut task = never();
        let cancelled = AtomicBool::new(false);
        let start = Instant::now();
        let out = drain(
            &mut task,
            std::future::pending(),
            Duration::from_millis(100),
            Duration::from_millis(100),
            || cancelled.store(true, Ordering::SeqCst),
        )
        .await;
        let took = start.elapsed();
        assert!(matches!(out, Drain::Abandoned));
        assert!(
            cancelled.load(Ordering::SeqCst),
            "engines were asked to cancel"
        );
        assert!(
            took >= Duration::from_millis(200),
            "waited the full bounds: {took:?}"
        );
        assert!(took < Duration::from_secs(2), "bounded: {took:?}");
        task.abort();
    }

    #[tokio::test]
    async fn second_signal_skips_the_deadline() {
        let mut task = never();
        let cancelled = AtomicBool::new(false);
        let start = Instant::now();
        let out = drain(
            &mut task,
            std::future::ready(()),
            LONG,
            Duration::from_millis(50),
            || cancelled.store(true, Ordering::SeqCst),
        )
        .await;
        assert!(matches!(out, Drain::Abandoned));
        assert!(cancelled.load(Ordering::SeqCst));
        assert!(start.elapsed() < Duration::from_secs(2));
        task.abort();
    }

    #[tokio::test]
    async fn drain_finishing_after_cancel_is_reported_as_cancelled() {
        let (tx, rx) = oneshot::channel::<()>();
        let mut task = tokio::spawn(async move {
            let _ = rx.await;
            Ok(())
        });
        let out = drain(
            &mut task,
            std::future::pending(),
            Duration::from_millis(50),
            LONG,
            move || {
                let _ = tx.send(());
            },
        )
        .await;
        assert!(matches!(out, Drain::Cancelled(Ok(()))));
    }
}

impl Drop for EmbeddedServerHandle {
    fn drop(&mut self) {
        self.trigger_shutdown();
    }
}

/// Start an in-process `hanzo-engine` HTTP server from a full TOML config file
/// (`command = "serve"`, multi-model, `zen7`, `num_loops` / `passes`, `[kai]`).
pub async fn serve_from_config(path: impl AsRef<Path>) -> Result<EmbeddedServerHandle> {
    hanzo_engine::initialize_logging();
    let config = load_cli_config(path.as_ref())?;
    match config {
        CliConfig::Serve(cfg) => start_serve_config(*cfg).await,
        CliConfig::Run(_) => bail!("embedded engine requires a `command = \"serve\"` TOML config"),
    }
}

/// Start an in-process `hanzo-engine` HTTP server from standard CLI argv
/// (supporting both `serve ...` and `from-config --file ...`).
pub async fn serve_from_args<I, T>(args: I) -> Result<EmbeddedServerHandle>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = Cli::try_parse_from(args)?;
    hanzo_engine::initialize_logging();
    match cli.command {
        Command::Serve {
            model_type,
            default_model,
            server,
            runtime,
            agent_options,
            sandbox,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            start_server(
                model_type,
                server,
                runtime,
                agent_options,
                sandbox,
                cli.global,
            )
            .await
        }
        Command::FromConfig { file } => serve_from_config(file).await,
        _ => bail!("embedded engine only supports `serve` and `from-config` subcommands"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_expected_prefix() {
        let v = version();
        assert!(v.starts_with("hanzo "), "unexpected version string: {v}");
        let stamped = env!("HANZO_ENGINE_VERSION");
        assert!(
            v.contains(stamped),
            "version string {v} must contain stamped HANZO_ENGINE_VERSION ({stamped})"
        );
        // Ensure version is no longer stuck at the stale 1.7.110 workspace string.
        assert_ne!(stamped, "1.7.110");
    }

    #[tokio::test]
    async fn serve_from_args_rejects_non_serve_subcommand() {
        let err = serve_from_args(["hanzo-engine", "doctor"])
            .await
            .err()
            .expect("doctor must be rejected by embedded serve entrypoint");
        assert!(
            err.to_string()
                .contains("only supports `serve` and `from-config`"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn serve_from_config_rejects_non_toml_path() {
        let err = serve_from_config("/nonexistent/config.json")
            .await
            .err()
            .expect("non-toml config must fail");
        assert!(err.to_string().contains(".toml"), "unexpected error: {err}");
    }

    #[test]
    fn cli_parses_from_config_and_serve_args_identically() {
        let parsed = Cli::try_parse_from([
            "hanzo-engine",
            "from-config",
            "--file",
            "/tmp/zen7-4model.toml",
        ])
        .expect("from-config must parse");
        assert!(matches!(parsed.command, Command::FromConfig { .. }));

        let parsed = Cli::try_parse_from([
            "hanzo-engine",
            "serve",
            "--port",
            "36900",
            "--host",
            "127.0.0.1",
            "--no-ui",
            "--no-advertise",
            "text",
            "-m",
            "zen7",
            "--num-loops",
            "3",
        ])
        .expect("serve args must parse");
        assert!(matches!(parsed.command, Command::Serve { .. }));
    }
}
