//! The request ledger: process-wide totals over finished requests, and one log line per finished
//! request.
//!
//! Every text generation finishes in `finish_or_add_toks_to_seq`, which hands its `Usage` to
//! [`record`]. The totals only grow, so `/metrics` serves them as Prometheus counters, and an
//! engine restarted inside the process does not reset them. Each choice of an `n > 1` request is
//! recorded as a request of its own, since each prefills and decodes on its own.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::response::Usage;

/// Below this many prefilled tokens the prefill is too short to time, so the ledger line shows
/// the count instead of a rate.
const RATED_PREFILL: usize = 2048;

static COUNTERS: Counters = Counters::new();

/// Counters over finished requests. Times are kept in microseconds so they add exactly.
struct Counters {
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    prompt_us: AtomicU64,
    generated: AtomicU64,
    decode_us: AtomicU64,
    cached: AtomicU64,
    drafted: AtomicU64,
    accepted: AtomicU64,
    structured: AtomicU64,
}

/// A read of the totals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    /// Finished requests.
    pub requests: u64,
    /// Prompt tokens prefilled: each prompt less the part the prefix cache served.
    pub prompt_tokens: u64,
    /// Seconds spent prefilling.
    pub prompt_seconds: f64,
    /// Tokens generated.
    pub generated: u64,
    /// Seconds spent decoding.
    pub decode_seconds: f64,
    /// Prompt tokens the prefix cache served.
    pub cached: u64,
    /// Tokens the speculative proposer drafted.
    pub drafted: u64,
    /// Drafted tokens the target accepted.
    pub accepted: u64,
    /// Requests decoded under a constraint: a JSON schema, a regex, a Lark or llguidance grammar.
    pub structured: u64,
}

fn micros(seconds: f32) -> u64 {
    (f64::from(seconds.max(0.0)) * 1e6).round() as u64
}

impl Counters {
    const fn new() -> Self {
        Self {
            requests: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            prompt_us: AtomicU64::new(0),
            generated: AtomicU64::new(0),
            decode_us: AtomicU64::new(0),
            cached: AtomicU64::new(0),
            drafted: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            structured: AtomicU64::new(0),
        }
    }

    fn add(&self, usage: &Usage, structured: bool) {
        let cached = usage.cached_prompt_tokens.min(usage.prompt_tokens);
        let add = |counter: &AtomicU64, value: u64| {
            counter.fetch_add(value, Ordering::Relaxed);
        };
        add(&self.prompt_tokens, (usage.prompt_tokens - cached) as u64);
        add(&self.prompt_us, micros(usage.total_prompt_time_sec));
        add(&self.generated, usage.completion_tokens as u64);
        add(&self.decode_us, micros(usage.total_completion_time_sec));
        add(&self.cached, cached as u64);
        add(&self.drafted, usage.draft_tokens as u64);
        add(&self.accepted, usage.draft_accepted as u64);
        add(&self.structured, u64::from(structured));
        // Last, so a reader that sees the request also sees its tokens.
        add(&self.requests, 1);
    }

    fn read(&self) -> Totals {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        Totals {
            requests: load(&self.requests),
            prompt_tokens: load(&self.prompt_tokens),
            prompt_seconds: load(&self.prompt_us) as f64 / 1e6,
            generated: load(&self.generated),
            decode_seconds: load(&self.decode_us) as f64 / 1e6,
            cached: load(&self.cached),
            drafted: load(&self.drafted),
            accepted: load(&self.accepted),
            structured: load(&self.structured),
        }
    }
}

/// The totals over every request this process has finished.
pub fn totals() -> Totals {
    COUNTERS.read()
}

/// Terminal lifecycle outcome for a request logged to the ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TerminalStatus {
    #[default]
    Completed,
    Canceled,
    Error,
}

impl TerminalStatus {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Canceled => "canceled",
            Self::Error => "error",
        }
    }
}

/// Process-lifetime identifier (`<pid_hex>-<boot_nanos_hex>`) disambiguating `seq=<id>` across
/// worker restarts or multi-worker log aggregation.
pub(crate) fn run_id() -> &'static str {
    static RUN_ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    RUN_ID.get_or_init(|| {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        format!("{pid:x}-{:08x}", nanos as u32)
    })
}

pub(crate) fn instance_id() -> &'static str {
    static INSTANCE_ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    INSTANCE_ID.get_or_init(|| {
        crate::engine_env_var("ENGINE_INSTANCE_ID", "HANZO_INSTANCE_ID")
            .ok()
            .map(|s| s.trim().replace(char::is_whitespace, "_"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "local".to_string())
    })
}

fn current_engine_slot() -> usize {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::thread::ThreadId;

    static SLOTS: OnceLock<Mutex<HashMap<ThreadId, usize>>> = OnceLock::new();
    let map = SLOTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let next = guard.len();
    *guard.entry(std::thread::current().id()).or_insert(next)
}

/// Logs the backwards-compatible `serve_api:` ledger line alongside a structured
/// `serve_trace:` line separating speculative verify rounds from stood-down plain steps,
/// active draft block sizes, LSA activation, adaptive stand-down reason, CUDA graph hits,
/// and terminal lifecycle status.
///
/// Both lines carry `inst=<instance_id> run=<run_id>-e<slot> seq=<id>`. Under concurrency,
/// multi-engine routing, or across worker restarts, lines pair uniquely by `(inst, run, seq)`.
pub(crate) fn record_with_trace(
    usage: &Usage,
    drafter: Option<&str>,
    structured: bool,
    trace: &crate::sequence::RequestExecutionTrace,
    seq_id: usize,
    status: TerminalStatus,
) {
    if matches!(status, TerminalStatus::Completed) {
        COUNTERS.add(usage, structured);
    }
    let inst = instance_id();
    let rid = format!("{}-e{}", run_id(), current_engine_slot());
    tracing::info!(
        "{} inst={inst} run={rid} seq={seq_id}",
        line(usage, drafter)
    );
    tracing::info!(
        "{}",
        with_identity(
            &trace_line_with_status(usage, drafter, trace, status),
            inst,
            &rid,
            seq_id
        )
    );
}

/// `serve_trace: inst=<inst> run=<run_id> seq=<id> mode=...`: composite identity first.
pub(crate) fn with_identity(trace_line: &str, inst: &str, rid: &str, seq_id: usize) -> String {
    match trace_line.strip_prefix("serve_trace: ") {
        Some(rest) => format!("serve_trace: inst={inst} run={rid} seq={seq_id} {rest}"),
        None => format!("{trace_line} inst={inst} run={rid} seq={seq_id}"),
    }
}

#[cfg(test)]
pub(crate) fn trace_line(
    usage: &Usage,
    drafter: Option<&str>,
    trace: &crate::sequence::RequestExecutionTrace,
) -> String {
    trace_line_with_status(usage, drafter, trace, TerminalStatus::Completed)
}

pub(crate) fn trace_line_with_status(
    usage: &Usage,
    drafter: Option<&str>,
    trace: &crate::sequence::RequestExecutionTrace,
    status: TerminalStatus,
) -> String {
    let used_spec = usage.draft_tokens > 0 || trace.speculative_rounds > 0;
    let spec_label = if used_spec {
        drafter.unwrap_or("spec")
    } else {
        "none"
    };
    let mode = if trace.stand_down_reason.is_some() && used_spec {
        let from = if trace.lsa_active {
            format!("{spec_label}+lsa")
        } else {
            spec_label.to_string()
        };
        let to = if trace.lsa_active { "lsa" } else { "dense" };
        format!("{from}->{to}")
    } else if used_spec && trace.lsa_active {
        format!("{spec_label}+lsa")
    } else if used_spec {
        spec_label.to_string()
    } else if trace.lsa_active {
        "lsa".to_string()
    } else {
        "dense".to_string()
    };

    let bs = if trace.draft_block_sizes.is_empty() {
        "none".to_string()
    } else {
        trace
            .draft_block_sizes
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("->")
    };

    let spec_accept_pct = if usage.draft_tokens > 0 {
        100.0 * (usage.draft_accepted as f64) / (usage.draft_tokens as f64)
    } else {
        0.0
    };
    let spec_commit = if trace.speculative_rounds > 0 {
        (trace.speculative_committed_tokens as f64) / (trace.speculative_rounds as f64)
    } else {
        0.0
    };
    let stand_down = trace.stand_down_reason.as_deref().unwrap_or("none");
    let prefill_ms = f64::from(usage.total_prompt_time_sec) * 1000.0;
    let decode_ms = f64::from(usage.total_completion_time_sec) * 1000.0;

    format!(
        "serve_trace: mode={mode} bs={bs} spec_rounds={} spec_committed={} plain_steps={} \
         drafted={} accepted={} spec_accept={spec_accept_pct:.1}% spec_commit={spec_commit:.2}/round \
         cuda_decode_graph=capture:{},replay:{} cuda_prefill_graph=capture:{},replay:{} \
         prefill_ms={prefill_ms:.1} decode_ms={decode_ms:.1} stand_down={stand_down} status={}",
        trace.speculative_rounds,
        trace.speculative_committed_tokens,
        trace.plain_decode_steps,
        usage.draft_tokens,
        usage.draft_accepted,
        trace.cuda_decode_graph_captures,
        trace.cuda_decode_graph_replays,
        trace.cuda_prefill_graph_captures,
        trace.cuda_prefill_graph_replays,
        status.as_str(),
    )
}

/// The ledger line, in the shape `bench-serving.py`'s pattern reads:
///
/// `serve_api: {name} {n} tok in {s}s = {rate} | [{r} rounds, commit {c}/round | ]prompt {p}[ ({k}
/// cached, {pct}%)], prefill {s}s` and then ` = {rate} t/s` when at least 2048 tokens were
/// prefilled, else ` ({new} new)`.
///
/// `name` is the drafter when it drafted for this request, else `batch`. Decode time is the decode
/// window only, from the end of prefill to the last token. A verify round commits its accepted
/// drafts plus one token and a plain decode step commits one, and the first token comes from the
/// prefill, so the decode ran `n - 1 - accepted` rounds and committed `(n - 1) / rounds` a round.
fn line(usage: &Usage, drafter: Option<&str>) -> String {
    let generated = usage.completion_tokens;
    let decode = f64::from(usage.total_completion_time_sec);
    let rate = if decode > 0.0 && generated > 1 {
        format!("{:.2} t/s", generated as f64 / decode)
    } else {
        "n/a".to_string()
    };
    let drafted = usage.draft_tokens > 0;
    let name = match drafter {
        Some(name) if drafted => name,
        None if drafted => "spec",
        _ => "batch",
    };
    let mut line = format!("serve_api: {name} {generated} tok in {decode:.2}s = {rate} | ");
    if drafted {
        let decoded = generated.saturating_sub(1);
        let rounds = decoded.saturating_sub(usage.draft_accepted).max(1);
        line += &format!(
            "{rounds} rounds, commit {:.2}/round | ",
            decoded as f64 / rounds as f64
        );
    }
    let prompt = usage.prompt_tokens;
    let cached = usage.cached_prompt_tokens.min(prompt);
    line += &format!("prompt {prompt}");
    if cached > 0 {
        line += &format!(
            " ({cached} cached, {:.1}%)",
            100.0 * cached as f64 / prompt as f64
        );
    }
    let prefill = f64::from(usage.total_prompt_time_sec);
    let new = prompt - cached;
    line += &format!(", prefill {prefill:.2}s");
    if new >= RATED_PREFILL && prefill > 0.0 {
        line += &format!(" = {:.0} t/s", new as f64 / prefill);
    } else {
        line += &format!(" ({new} new)");
    }
    line
}

#[cfg(test)]
mod tests {
    use super::{line, Counters, Totals};
    use crate::response::Usage;

    /// `bench-serving.py`'s ledger pattern, verbatim.
    const BENCH: &str = concat!(
        r"serve_api: (\w+) (\d+) tok in ([\d.]+)s = ([\d.]+) t/s \| ",
        r"(\d+) rounds, commit ([\d.]+)/round \| prompt (\d+)",
        r"(?: \((\d+) cached(?:, [\d.]+%)?\))?, prefill ([\d.]+)s"
    );

    fn usage(prompt: usize, cached: usize, generated: usize) -> Usage {
        Usage {
            prompt_tokens: prompt,
            cached_prompt_tokens: cached,
            completion_tokens: generated,
            total_tokens: prompt + generated,
            total_prompt_time_sec: 0.5,
            total_completion_time_sec: 2.0,
            ..Usage::default()
        }
    }

    fn fields(line: &str) -> Vec<String> {
        let re = regex::Regex::new(BENCH).unwrap();
        let caps = re
            .captures(line)
            .unwrap_or_else(|| panic!("unparsed: {line}"));
        caps.iter()
            .skip(1)
            .map(|m| m.map_or(String::new(), |m| m.as_str().to_string()))
            .collect()
    }

    /// A speculative request: rounds and commit per round are derived from the accepted drafts,
    /// and the bench's pattern reads every field.
    #[test]
    fn a_drafted_request_reads_as_the_bench_expects() {
        let usage = Usage {
            draft_tokens: 240,
            draft_accepted: 150,
            ..usage(100, 0, 201)
        };
        let text = line(&usage, Some("mtp"));
        assert_eq!(
            text,
            "serve_api: mtp 201 tok in 2.00s = 100.50 t/s | 50 rounds, commit 4.00/round \
             | prompt 100, prefill 0.50s (100 new)"
        );
        assert_eq!(
            fields(&text),
            ["mtp", "201", "2.00", "100.50", "50", "4.00", "100", "", "0.50"]
        );
    }

    /// A cached prompt shows its cached share, and a long prefill its rate.
    #[test]
    fn a_cached_prompt_and_a_long_prefill() {
        let usage = Usage {
            draft_tokens: 8,
            draft_accepted: 4,
            ..usage(10_000, 4_000, 11)
        };
        let text = line(&usage, Some("dflash"));
        assert_eq!(
            text,
            "serve_api: dflash 11 tok in 2.00s = 5.50 t/s | 6 rounds, commit 1.67/round \
             | prompt 10000 (4000 cached, 40.0%), prefill 0.50s = 12000 t/s"
        );
        assert_eq!(fields(&text)[7], "4000");
    }

    /// No drafts: `batch`, no rounds, so the bench's pattern (which needs rounds) skips it, as it
    /// skips serial requests. One token has no decode rate.
    #[test]
    fn an_undrafted_request_is_batch() {
        let text = line(&usage(7, 0, 1), Some("mtp"));
        assert_eq!(
            text,
            "serve_api: batch 1 tok in 2.00s = n/a | prompt 7, prefill 0.50s (7 new)"
        );
        assert!(!regex::Regex::new(BENCH).unwrap().is_match(&text));
        // Drafts with no attached drafter recorded still name speculation.
        let drafted = Usage {
            draft_tokens: 3,
            ..usage(7, 0, 5)
        };
        assert!(line(&drafted, None).starts_with("serve_api: spec 5 tok"));
    }

    /// The totals add prefilled (not cached) prompt tokens, times in seconds, and the rest as sent.
    #[test]
    fn totals_add_each_request() {
        let counters = Counters::new();
        assert_eq!(counters.read(), Totals::default());
        counters.add(
            &Usage {
                draft_tokens: 12,
                draft_accepted: 9,
                ..usage(100, 40, 20)
            },
            true,
        );
        counters.add(&usage(50, 0, 5), false);
        assert_eq!(
            counters.read(),
            Totals {
                requests: 2,
                prompt_tokens: 110,
                prompt_seconds: 1.0,
                generated: 25,
                decode_seconds: 4.0,
                cached: 40,
                drafted: 12,
                accepted: 9,
                structured: 1,
            }
        );
    }

    #[test]
    fn serve_trace_separates_spec_rounds_stand_down_lsa_and_cuda_graphs() {
        use crate::sequence::RequestExecutionTrace;

        let u = Usage {
            draft_tokens: 28,
            draft_accepted: 5,
            ..usage(30_000, 0, 96)
        };
        let trace = RequestExecutionTrace {
            lsa_active: true,
            speculative_rounds: 4,
            speculative_committed_tokens: 9,
            plain_decode_steps: 86,
            draft_block_sizes: vec![8],
            stand_down_reason: Some(
                "slower_than_plain_probe(spec=83.58ms/tok>=est_plain=27.34ms/tok,mean_commit=2.25)"
                    .to_string(),
            ),
            cuda_decode_graph_captures: 0,
            cuda_decode_graph_replays: 0,
            cuda_prefill_graph_captures: 0,
            cuda_prefill_graph_replays: 0,
            ..RequestExecutionTrace::default()
        };
        let s = super::trace_line(&u, Some("dflash"), &trace);
        assert!(s.contains("mode=dflash+lsa->lsa "), "got: {s}");
        assert!(s.contains("bs=8 "), "got: {s}");
        assert!(
            s.contains("spec_rounds=4 spec_committed=9 plain_steps=86 drafted=28 accepted=5 spec_accept=17.9% spec_commit=2.25/round"),
            "got: {s}"
        );
        assert!(
            s.contains(
                "cuda_decode_graph=capture:0,replay:0 cuda_prefill_graph=capture:0,replay:0"
            ),
            "got: {s}"
        );
        assert!(
            s.contains("stand_down=slower_than_plain_probe("),
            "got: {s}"
        );

        let recovered = RequestExecutionTrace {
            lsa_active: false,
            speculative_rounds: 4,
            speculative_committed_tokens: 6,
            plain_decode_steps: 89,
            draft_block_sizes: vec![8, 16],
            stand_down_reason: Some(
                "warmup_low_commit(mean_commit=1.50,spec=30.00ms/tok)".to_string(),
            ),
            cuda_decode_graph_captures: 1,
            cuda_decode_graph_replays: 88,
            cuda_prefill_graph_captures: 1,
            cuda_prefill_graph_replays: 0,
            ..RequestExecutionTrace::default()
        };
        let r = super::trace_line(&u, Some("dflash"), &recovered);
        assert!(r.contains("mode=dflash->dense "), "got: {r}");
        assert!(r.contains("bs=8->16 "), "got: {r}");
        assert!(
            r.contains("cuda_decode_graph=capture:1,replay:88 "),
            "got: {r}"
        );

        let dense = super::trace_line(&usage(128, 0, 32), None, &RequestExecutionTrace::default());
        assert!(
            dense.contains("mode=dense bs=none spec_rounds=0 "),
            "got: {dense}"
        );
        assert!(
            dense.ends_with("stand_down=none status=completed"),
            "got: {dense}"
        );
    }

    /// Both lines carry `(run, seq)` and terminal status; the tagged `serve_api` line still reads
    /// as `bench-serving.py` expects (its pattern is unanchored at the end).
    #[test]
    fn ledger_lines_carry_identity_status_and_stay_bench_compatible() {
        use super::TerminalStatus;
        use crate::sequence::RequestExecutionTrace;

        let u = Usage {
            draft_tokens: 8,
            draft_accepted: 4,
            ..usage(10_000, 4_000, 11)
        };
        let inst = super::instance_id();
        let rid = format!("{}-e0", super::run_id());
        assert!(!inst.is_empty() && !rid.is_empty());
        let api = format!(
            "{} inst={inst} run={rid} seq={}",
            line(&u, Some("dflash")),
            42
        );
        assert!(
            api.ends_with(&format!(" inst={inst} run={rid} seq=42")),
            "got: {api}"
        );
        assert_eq!(fields(&api)[0], "dflash");
        assert_eq!(fields(&api)[7], "4000");

        let tr = super::with_identity(
            &super::trace_line(&u, Some("dflash"), &RequestExecutionTrace::default()),
            inst,
            &rid,
            42,
        );
        assert!(
            tr.starts_with(&format!("serve_trace: inst={inst} run={rid} seq=42 mode=")),
            "got: {tr}"
        );
        assert!(
            tr.ends_with("stand_down=none status=completed"),
            "got: {tr}"
        );

        let canceled = super::trace_line_with_status(
            &u,
            None,
            &RequestExecutionTrace::default(),
            TerminalStatus::Canceled,
        );
        assert!(canceled.ends_with("status=canceled"), "got: {canceled}");

        let errored = super::trace_line_with_status(
            &u,
            None,
            &RequestExecutionTrace::default(),
            TerminalStatus::Error,
        );
        assert!(errored.ends_with("status=error"), "got: {errored}");
    }
}
