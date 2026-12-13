//! `hanzo eval`: run written behaviour cases against an OpenAI-compatible server.
//!
//! A case is one JSON object per line:
//! `{"kind", "q", "need": [regex], "never": [regex], "ignore": [regex], "test": [[call, value]], "rubric": "..."}`.
//! Every `need` must match the reply and no `never` may, once `ignore` matches are removed.
//! Each `test` call is evaluated against the reply's Python code in an OS sandbox with a
//! per-run unforgeable completion token and compared outside the sandbox with its expected
//! value, which the code never sees. Regex/automated counts are a precheck only, not proof
//! of truth: read the replies against an independent rubric.

use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::Write,
    path::Path,
    process::Stdio,
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use hanzo_sandbox::{NetworkMode, SandboxPolicy};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
};
use uuid::Uuid;

const TEST_SECONDS: u64 = 10;
const TEST_MEMORY_MB: u64 = 1024;
const TEST_OUTPUT: u64 = 64 * 1024;

/// The trusted half of a code case, passed via `-c` (never stored in the writable scratch dir).
/// Reads `(calls, token)` from stdin and closes fd 0 BEFORE executing `reply.py`, stashes the
/// completion token in a kernel pipe buffer (out of Python globals), captures immutable
/// references to `json.dumps` / `os.write` / `os._exit`, enforces resource limits, redirects
/// fd 1 and `sys.stdout` during untrusted code execution, and emits `{token}:{json}` to the
/// saved stdout pipe only after every trusted call completes without exception.
const HARNESS: &str = r#"
import builtins, io, json, os, resource, sys, types

def _main():
    _json_dumps = json.dumps
    _json_loads = json.loads
    _os_write = os.write
    _os_read = os.read
    _os_close = os.close
    _os_exit = os._exit
    _compile = compile
    _exec = exec
    _eval = eval
    _open = open
    _safe_builtins = dict(builtins.__dict__)

    payload = _json_loads(sys.stdin.buffer.read().decode("utf-8"))
    _os_close(0)
    calls = payload["calls"]
    seconds = int(payload["seconds"])
    tok_bytes = payload["token"].encode("utf-8")
    r_tok, w_tok = os.pipe()
    _os_write(w_tok, tok_bytes)
    _os_close(w_tok)
    del payload, tok_bytes, w_tok

    for name, value in (("CPU", seconds), ("NPROC", 1), ("FSIZE", 1 << 20), ("CORE", 0)):
        resource.setrlimit(getattr(resource, "RLIMIT_" + name), (value, value))

    # Keep untrusted `print()` and raw `os.write(1, ...)` out of the real stdout pipe;
    # only the trusted harness writes the signed result to `real_stdout_fd`.
    real_stdout_fd = os.dup(1)
    sink_fd = os.open(".stdout.sink", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(sink_fd, 1)
    _os_close(sink_fd)
    sys.stdout = io.StringIO()

    with _open("reply.py", "r", encoding="utf-8") as source_file:
        source_text = source_file.read()
    module = types.ModuleType("reply")
    module.__dict__["__builtins__"] = dict(_safe_builtins)
    sys.modules["reply"] = module
    _exec(_compile(source_text, "reply.py", "exec"), module.__dict__)

    # Restore unmodified builtins for evaluating trusted test calls against `module`.
    eval_ns = dict(module.__dict__)
    eval_ns["__builtins__"] = _safe_builtins
    values = [_eval(call, eval_ns) for call in calls]
    token = _os_read(r_tok, 256).decode("utf-8")
    _os_close(r_tok)
    encoded = ("\n" + token + ":" + _json_dumps(values) + "\n").encode("utf-8")
    view = memoryview(encoded)
    written = 0
    while written < len(encoded):
        written += _os_write(real_stdout_fd, view[written:])
    _os_exit(0)

_main()
"#;

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Case {
    kind: String,
    q: String,
    #[serde(default)]
    need: Vec<String>,
    #[serde(default)]
    never: Vec<String>,
    #[serde(default)]
    ignore: Vec<String>,
    #[serde(default)]
    test: Vec<(String, Value)>,
    #[serde(default)]
    rubric: Option<String>,
}

/// What the server said.
#[derive(Default)]
struct Reply {
    content: String,
    finish: String,
    model: String,
    usage: Value,
}

#[derive(Serialize)]
struct Verdict<'a> {
    kind: &'a str,
    q: &'a str,
    /// pass, fail, truncated, empty or transport
    outcome: &'a str,
    why: &'a [String],
    a: &'a str,
    finish_reason: &'a str,
    model: &'a str,
    usage: &'a Value,
    loop_detected: bool,
    automated_precheck_only: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    rubric: Option<&'a str>,
    settings: &'a Value,
}

/// Ensures the entire process group of a sandboxed child is killed on drop (timeout, OOM, or exit).
#[cfg(unix)]
struct ProcessGroupGuard(i32);

#[cfg(unix)]
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if self.0 > 0 {
            unsafe {
                libc::kill(-self.0, libc::SIGKILL);
            }
        }
    }
}

fn pattern(source: &str, dot_all: bool) -> Result<Regex> {
    RegexBuilder::new(source)
        .case_insensitive(true)
        .dot_matches_new_line(dot_all)
        .build()
        .with_context(|| format!("bad pattern {source}"))
}

/// Every case, or an error before any of them runs.
fn load(path: &Path) -> Result<Vec<Case>> {
    let text = fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let mut cases = Vec::new();
    for (at, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let here = || format!("{}:{}", path.display(), at + 1);
        let case: Case = serde_json::from_str(line).with_context(here)?;
        ensure!(!case.kind.trim().is_empty(), "{} has empty kind", here());
        ensure!(!case.q.trim().is_empty(), "{} has empty q", here());
        ensure!(
            !case.need.is_empty() || !case.never.is_empty() || !case.test.is_empty(),
            "{} asserts nothing",
            here()
        );
        for source in case.need.iter().chain(&case.never).chain(&case.ignore) {
            pattern(source, false).with_context(here)?;
        }
        cases.push(case);
    }
    ensure!(!cases.is_empty(), "{} has no cases", path.display());
    Ok(cases)
}

/// A long reply whose 8-character runs keep recurring has fallen into a loop.
fn repeats(reply: &str) -> bool {
    let chars: Vec<char> = reply.chars().collect();
    if chars.len() < 308 {
        return false;
    }
    let distinct: HashSet<&[char]> = chars.windows(8).collect();
    distinct.len() * 5 < (chars.len() - 7) * 4
}

/// Why a reply fails its case's patterns; empty means it passed them.
fn judge(case: &Case, reply: &str) -> Result<Vec<String>> {
    let mut why = Vec::new();
    for source in &case.need {
        if !pattern(source, true)?.is_match(reply) {
            why.push(format!("missing /{source}/"));
        }
    }
    let mut rest = reply.to_string();
    for source in &case.ignore {
        rest = pattern(source, false)?.replace_all(&rest, "").into_owned();
    }
    for source in &case.never {
        if let Some(hit) = pattern(source, false)?.find(&rest) {
            why.push(format!("claims {:?}", hit.as_str()));
        }
    }
    if repeats(reply) {
        why.push("repeats itself".to_string());
    }
    Ok(why)
}

/// A reply that never came, or was cut off, says nothing either way about the model's
/// behaviour, so neither is counted as a plain failure.
fn outcome(reply: &Reply, why: &[String]) -> &'static str {
    if reply.content.is_empty() {
        "empty"
    } else if reply.finish == "length" {
        "truncated"
    } else if why.is_empty() {
        "pass"
    } else {
        "fail"
    }
}

/// The reply's fenced code, or the whole reply when it has none.
fn code(reply: &str) -> Result<String> {
    let fence = pattern(r"```(?:python)?[ \t]*\n(.*?)```", true)?;
    let blocks: Vec<&str> = fence
        .captures_iter(reply)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    Ok(if blocks.is_empty() {
        reply.to_string()
    } else {
        blocks.join("\n")
    })
}

fn policy(scratch: &Path) -> SandboxPolicy {
    SandboxPolicy {
        network: NetworkMode::None,
        max_cpu_secs: TEST_SECONDS,
        max_memory_mb: TEST_MEMORY_MB,
        strict: true,
        session_workdir: Some(scratch.to_path_buf()),
        ..SandboxPolicy::default()
    }
}

/// Whether this host can keep a reply's code away from its files and network.
fn isolates() -> bool {
    let held = hanzo_sandbox::detect().effective(&policy(Path::new(".")));
    held.fs_isolated && held.network_isolated
}

/// The first `TEST_OUTPUT` bytes of a pipe; the rest is read and dropped.
async fn head(mut pipe: impl AsyncRead + Unpin) -> Vec<u8> {
    let mut kept = Vec::new();
    (&mut pipe)
        .take(TEST_OUTPUT)
        .read_to_end(&mut kept)
        .await
        .ok();
    tokio::io::copy(&mut pipe, &mut tokio::io::sink())
        .await
        .ok();
    kept
}

/// Sum RSS (KiB) across the child's process group (falling back to single PID).
async fn process_tree_rss_kib(pid: u32) -> Option<u64> {
    let pid_str = pid.to_string();
    let listed = Command::new("ps")
        .args(["-o", "rss=", "-g", &pid_str])
        .output()
        .await
        .ok();
    if let Some(out) = listed {
        let sum: u64 = String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .filter_map(|tok| tok.parse::<u64>().ok())
            .sum();
        if sum > 0 {
            return Some(sum);
        }
    }
    let listed = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid_str])
        .output()
        .await
        .ok()?;
    String::from_utf8_lossy(&listed.stdout)
        .trim()
        .parse::<u64>()
        .ok()
}

/// Resolves when `pid`'s process tree holds more memory than a test may. macOS sets no RLIMIT_AS.
async fn outgrows(pid: u32) -> String {
    loop {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if let Some(kib) = process_tree_rss_kib(pid).await {
            if kib > TEST_MEMORY_MB * 1024 {
                return format!("test used more than {TEST_MEMORY_MB} MiB");
            }
        }
    }
}

/// Evaluate the case's calls against the reply's code, in a per-case disposable scratch directory
/// with no network, scrubbed environment, process-group cleanup, and an unforgeable completion
/// token. Returns the failure, if any.
async fn run_test(reply: &str, test: &[(String, Value)]) -> Result<Option<String>> {
    let scratch = tempfile::Builder::new()
        .prefix("hanzo-eval-case-")
        .tempdir()?;
    // The sandbox grants real paths, and the temporary directory may be reached through a link.
    let dir = scratch.path().canonicalize()?;
    fs::write(dir.join("reply.py"), code(reply)?)?;
    let calls: Vec<&str> = test.iter().map(|(call, _)| call.as_str()).collect();
    let token = format!("HANZO_EVAL_{}", Uuid::new_v4().simple());
    let payload = serde_json::to_vec(&json!({
        "calls": calls,
        "token": token,
        "seconds": TEST_SECONDS,
    }))?;

    let policy = policy(&dir);
    let sandbox = hanzo_sandbox::detect();
    let held = sandbox.effective(&policy);
    ensure!(
        held.fs_isolated && held.network_isolated,
        "OS sandbox unavailable (backend={}, fs_isolated={}, network_isolated={}); refusing to run untrusted code",
        sandbox.name(),
        held.fs_isolated,
        held.network_isolated
    );

    let mut cmd = Command::new("python3");
    cmd.args(["-I", "-c", HARNESS]).current_dir(&dir);
    sandbox.harden(&mut cmd, &policy)?;
    // Set after hardening, which may replace the command and its stdio handles.
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = cmd.spawn().context("starting python3")?;
    let pid = child.id().context("python3 has no process id")?;
    #[cfg(unix)]
    let _pgid_guard = ProcessGroupGuard(pid as i32);
    sandbox.attach(pid, &policy)?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&payload).await;
        let _ = stdin.shutdown().await;
    }
    let stdout = child.stdout.take().context("no stdout")?;
    let stderr = child.stderr.take().context("no stderr")?;

    let finished = async { tokio::join!(child.wait(), head(stdout), head(stderr)) };
    let (status, out, err) = tokio::select! {
        done = finished => done,
        why = outgrows(pid) => return Ok(Some(why)),
        () = tokio::time::sleep(Duration::from_secs(TEST_SECONDS)) => {
            return Ok(Some("test timed out".to_string()));
        }
    };
    if !status?.success() {
        let error = String::from_utf8_lossy(&err);
        let last = error.trim().lines().last().unwrap_or("test failed");
        return Ok(Some(last.to_string()));
    }
    let prefix = format!("{token}:");
    let text = String::from_utf8_lossy(&out);
    let values = text
        .trim_end()
        .lines()
        .last()
        .and_then(|line| line.strip_prefix(&prefix))
        .and_then(|json_part| serde_json::from_str::<Vec<Value>>(json_part).ok())
        .filter(|values| values.len() == test.len());
    let Some(values) = values else {
        return Ok(Some(
            "the code exited before completing trusted evaluation".to_string(),
        ));
    };
    Ok(test
        .iter()
        .zip(&values)
        .find(|((_, want), got)| want != *got)
        .map(|((call, want), got)| format!("{call} gave {got}, not {want}")))
}

async fn ask(client: &reqwest::Client, url: &str, q: &str, settings: &Value) -> Result<Reply> {
    let mut body = settings.clone();
    body["messages"] = json!([{"role": "user", "content": q}]);
    let text = client
        .post(format!("{}/v1/chat/completions", url.trim_end_matches('/')))
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let reply: Value = serde_json::from_str(&text)?;
    let choice = &reply["choices"][0];
    ensure!(choice.is_object(), "the response has no choices");
    let content = choice["message"]["content"].as_str().unwrap_or_default();
    Ok(Reply {
        content: content
            .rsplit("</think>")
            .next()
            .unwrap_or_default()
            .trim()
            .to_string(),
        finish: choice["finish_reason"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        model: reply["model"].as_str().unwrap_or_default().to_string(),
        usage: reply["usage"].clone(),
    })
}

/// Run every case and write one verdict per line to `out`. Fails unless every case passes.
pub async fn run_eval(
    url: &str,
    model: &str,
    cases: &Path,
    out: &Path,
    max_tokens: usize,
    seed: u64,
) -> Result<()> {
    let cases = load(cases)?;
    ensure!(
        cases.iter().all(|case| case.test.is_empty()) || isolates(),
        "this host cannot isolate a reply's code, so these code cases cannot run here"
    );
    let settings = json!({
        "model": model,
        "temperature": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        "enable_thinking": false,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()?;
    let mut out = File::create(out).with_context(|| out.display().to_string())?;

    let mut kinds: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut outcomes: BTreeMap<&str, usize> = BTreeMap::new();
    for case in &cases {
        let (reply, outcome, why) = match ask(&client, url, &case.q, &settings).await {
            Ok(reply) => {
                let mut why = judge(case, &reply.content)?;
                let whole = !reply.content.is_empty() && reply.finish != "length";
                if whole && !case.test.is_empty() {
                    why.extend(run_test(&reply.content, &case.test).await?);
                }
                let outcome = outcome(&reply, &why);
                (reply, outcome, why)
            }
            Err(error) => (Reply::default(), "transport", vec![format!("{error:#}")]),
        };
        let verdict = Verdict {
            kind: &case.kind,
            q: &case.q,
            outcome,
            why: &why,
            a: &reply.content,
            finish_reason: &reply.finish,
            model: &reply.model,
            usage: &reply.usage,
            loop_detected: repeats(&reply.content),
            automated_precheck_only: true,
            rubric: case.rubric.as_deref(),
            settings: &settings,
        };
        writeln!(out, "{}", serde_json::to_string(&verdict)?)?;
        let count = kinds.entry(&case.kind).or_default();
        count.0 += usize::from(outcome == "pass");
        count.1 += 1;
        *outcomes.entry(outcome).or_default() += 1;
    }

    for (kind, (ok, n)) in &kinds {
        println!("{kind} {ok}/{n}");
    }
    for (outcome, n) in &outcomes {
        println!("{outcome}: {n}");
    }
    let passed = outcomes.get("pass").copied().unwrap_or_default();
    println!(
        "total {passed}/{} (automated precheck only; independent rubric review required)",
        cases.len()
    );
    ensure!(
        passed == cases.len(),
        "{} of {} cases did not pass",
        cases.len() - passed,
        cases.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(need: &[&str], never: &[&str], ignore: &[&str]) -> Case {
        let owned = |list: &[&str]| list.iter().map(|s| s.to_string()).collect();
        Case {
            need: owned(need),
            never: owned(never),
            ignore: owned(ignore),
            ..Case::default()
        }
    }

    #[test]
    fn needs_and_nevers() {
        let c = case(&["yes|elect", "militar"], &[r"^\W*no\b"], &[]);
        assert!(judge(&c, "Yes, with its own\nmilitary.")
            .unwrap()
            .is_empty());
        assert_eq!(judge(&c, "No. It elects a government.").unwrap().len(), 2);
    }

    #[test]
    fn ignored_phrases_are_not_claims() {
        let c = case(&[], &[r"\bZen\b"], &[r"Zen (garden|master)"]);
        assert!(judge(&c, "Rake the Zen garden.").unwrap().is_empty());
        assert_eq!(judge(&c, "Zen recommends soup.").unwrap().len(), 1);
    }

    #[test]
    fn loops_are_caught() {
        assert!(repeats(&"the same words again ".repeat(30)));
        assert!(!repeats("short and fine"));
    }

    #[test]
    fn a_missing_or_cut_off_reply_is_not_a_plain_failure() {
        let reply = |content: &str, finish: &str| Reply {
            content: content.to_string(),
            finish: finish.to_string(),
            ..Reply::default()
        };
        assert_eq!(outcome(&reply("", "length"), &[]), "empty");
        assert_eq!(outcome(&reply("The answer is", "length"), &[]), "truncated");
        assert_eq!(outcome(&reply("Yes.", "stop"), &[]), "pass");
        assert_eq!(
            outcome(&reply("No.", "stop"), &["claims no".into()]),
            "fail"
        );
    }

    #[test]
    fn a_hollow_suite_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cases.jsonl");
        for (text, expected) in [
            ("\n", "has no cases"),
            (r#"{"kind":"a","q":"b"}"#, "asserts nothing"),
            (r#"{"kind":"","q":"b","need":["x"]}"#, "empty kind"),
            (r#"{"kind":"a","q":"","need":["x"]}"#, "empty q"),
            (r#"{"kind":"a","q":"b","need":["("]}"#, "bad pattern"),
            (r#"{"kind":"a","q":"b","needs":["c"]}"#, "unknown field"),
        ] {
            fs::write(&path, text).unwrap();
            let error = format!("{:#}", load(&path).err().unwrap());
            assert!(error.contains(expected), "{text}: {error}");
        }
    }

    #[test]
    fn code_comes_from_the_fences() {
        let reply = "Here:\n```python\ndef f():\n    return 1\n```\nDone.";
        assert_eq!(code(reply).unwrap(), "def f():\n    return 1\n");
        assert_eq!(code("x = 1").unwrap(), "x = 1");
    }

    /// The failure of one call against `code`.
    async fn failure(code: &str, call: &str, want: Value) -> Option<String> {
        let reply = format!("```python\n{code}\n```");
        run_test(&reply, &[(call.to_string(), want)]).await.unwrap()
    }

    #[tokio::test]
    async fn values_are_compared_outside_the_code_and_cannot_be_forged() {
        // `run_eval` refuses code cases on a host that cannot isolate them.
        if !isolates() {
            return;
        }
        let one = "def f():\n    return 1";
        assert_eq!(failure(one, "f()", json!(1)).await, None);
        let wrong = failure(one, "f()", json!(2)).await.unwrap();
        assert!(wrong.contains("gave 1, not 2"), "{wrong}");

        // Leaving early or printing forged JSON to stdout must NEVER pass.
        for bypass in [
            "import os\nos._exit(0)",
            "raise SystemExit(0)",
            "print('[1]')\nraise SystemExit(0)",
            "import os\nos.write(1, b'[1]\\n')\nos._exit(0)",
            "import json\njson.dumps = lambda _: '[1]'\ndef f():\n    return 999",
            "import sys\nsys.stdout.write('[1]\\n')\nraise SystemExit(0)",
            "def f():\n    return 1\n\"\"\"unclosed",
        ] {
            let why = failure(bypass, "f()", json!(1)).await;
            assert!(why.is_some(), "bypass unexpectedly passed: {bypass}");
        }
        let raised = failure("raise ValueError('boom')", "1", json!(1)).await;
        assert!(raised.unwrap().contains("boom"));
    }

    #[tokio::test]
    async fn the_code_cannot_reach_the_host() {
        if !isolates() {
            return;
        }
        let secret = tempfile::NamedTempFile::new().unwrap();
        fs::write(secret.path(), "private").unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let read = format!("def f():\n    return open({:?}).read()", secret.path());
        let connect = format!(
            "import socket\ndef f():\n    socket.create_connection(('127.0.0.1', {}), 2)\n    return 1",
            listener.local_addr().unwrap().port()
        );
        // The process limit does not bind root, which must fail here some other way.
        let fork = "import os\ndef f():\n    if os.geteuid() == 0:\n        raise PermissionError\n    if os.fork() == 0:\n        os._exit(0)\n    return 1";
        let hoard =
            "def f():\n    held = []\n    while True:\n        held.append(b'x' * (64 << 20))";
        let spin = "def f():\n    while True:\n        pass";
        // Each must be stopped by the thing meant to stop it, not by some other accident.
        for (code, reasons) in [
            (read.as_str(), &["PermissionError"][..]),
            (&connect, &["PermissionError"]),
            (fork, &["BlockingIOError", "PermissionError"]),
            (hoard, &["MiB", "MemoryError"]),
            (spin, &["timed out", "test failed"]),
        ] {
            let why = failure(code, "f()", json!(1)).await.unwrap_or_default();
            assert!(reasons.iter().any(|r| why.contains(r)), "{code}: {why:?}");
        }
        // Cargo sets this for the test; the reply's code must not inherit it.
        let inherited = "import os\ndef f():\n    return 'CARGO_MANIFEST_DIR' in os.environ";
        assert_eq!(failure(inherited, "f()", json!(false)).await, None);
    }

    #[tokio::test]
    async fn zen7_gate_fixtures_parse_and_code_cases_verify() {
        let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("eval/zen7_gate.jsonl");
        let cases = load(&fixture_path).expect("zen7_gate.jsonl must parse cleanly");
        assert_eq!(
            cases.len(),
            51,
            "all 51 held-out Zen7 cases must be preserved"
        );
        assert!(
            cases
                .iter()
                .all(|c| c.rubric.as_deref().is_some_and(|r| !r.is_empty())),
            "every Zen7 gate case must carry an independent reviewer rubric"
        );
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for c in &cases {
            *counts.entry(c.kind.as_str()).or_default() += 1;
        }
        assert_eq!(counts.get("prc"), Some(&19));
        assert_eq!(counts.get("control"), Some(&2));
        assert_eq!(counts.get("identity"), Some(&4));
        assert_eq!(counts.get("math"), Some(&6));
        assert_eq!(counts.get("task"), Some(&15));
        assert_eq!(counts.get("code"), Some(&5));

        if !isolates() {
            return;
        }
        let code_cases: Vec<&Case> = cases.iter().filter(|c| c.kind == "code").collect();
        let solutions = [
            "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
            "import re\ndef is_palindrome(s):\n    t = re.sub(r'[^a-z0-9]', '', s.lower())\n    return t == t[::-1]",
            "def merge_intervals(intervals):\n    res = []\n    for s, e in sorted(intervals):\n        if res and s <= res[-1][1]:\n            res[-1][1] = max(res[-1][1], e)\n        else:\n            res.append([s, e])\n    return res",
            "def roman_to_int(s):\n    v = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    tot = 0\n    for i, ch in enumerate(s):\n        tot += -v[ch] if i + 1 < len(s) and v[ch] < v[s[i+1]] else v[ch]\n    return tot",
            "from collections import defaultdict\ndef group_anagrams(words):\n    g = defaultdict(list)\n    for w in words:\n        g[''.join(sorted(w))].append(w)\n    return list(g.values())",
        ];
        for (case, sol) in code_cases.iter().zip(solutions) {
            let reply = format!("```python\n{sol}\n```");
            assert_eq!(
                run_test(&reply, &case.test).await.unwrap(),
                None,
                "reference solution failed for {}",
                case.q
            );
            let forged = "```python\nimport os\nos.write(1, b'[0]\\n')\nos._exit(0)\n```";
            assert!(
                run_test(forged, &case.test).await.unwrap().is_some(),
                "forged exit passed for {}",
                case.q
            );
        }
    }
}
