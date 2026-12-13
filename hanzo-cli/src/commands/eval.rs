//! `hanzo eval`: run written behaviour cases against an OpenAI-compatible server.
//!
//! A case is one JSON object per line:
//! `{"kind", "q", "need": [regex], "never": [regex], "ignore": [regex], "test": [[call, value]]}`.
//! Every `need` must match the reply and no `never` may, once `ignore` matches are removed.
//! Each `test` call is evaluated against the reply's Python code in the OS sandbox and compared
//! here with its value, which the code never sees. A pass is not proof of truth: read the
//! replies.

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
    io::{AsyncRead, AsyncReadExt},
    process::Command,
};

const TEST_SECONDS: u64 = 10;
const TEST_MEMORY_MB: u64 = 1024;
const TEST_OUTPUT: u64 = 64 * 1024;

/// The trusted half of a code case. Before it loads any of the reply's code it gives up the
/// right to fork (which does not bind root) and bounds its CPU time and file sizes; then it
/// prints the value of each call.
const HARNESS: &str = r#"
import json, resource, sys, types
seconds = int(sys.argv[2])
for name, value in (("CPU", seconds), ("NPROC", 1), ("FSIZE", 1 << 20), ("CORE", 0)):
    resource.setrlimit(getattr(resource, "RLIMIT_" + name), (value, value))
module = sys.modules["reply"] = types.ModuleType("reply")
with open("reply.py") as source:
    exec(compile(source.read(), "reply.py", "exec"), module.__dict__)
values = [eval(call, module.__dict__) for call in json.loads(sys.argv[1])]
sys.stdout.write("\n" + json.dumps(values) + "\n")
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
    settings: &'a Value,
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

/// Resolves when `pid` holds more memory than a test may. macOS sets no such limit itself.
async fn outgrows(pid: u32) -> String {
    loop {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let listed = Command::new("ps")
            .args(["-o", "rss=", "-p"])
            .arg(pid.to_string())
            .output()
            .await;
        let Ok(listed) = listed else {
            return "cannot watch the test's memory".to_string();
        };
        let kib = String::from_utf8_lossy(&listed.stdout)
            .trim()
            .parse::<u64>();
        if kib.is_ok_and(|kib| kib > TEST_MEMORY_MB * 1024) {
            return format!("test used more than {TEST_MEMORY_MB} MiB");
        }
    }
}

/// Evaluate the case's calls against the reply's code, in a scratch directory of its own with no
/// network and nothing else of the host's to read or write. Returns the failure, if any.
async fn run_test(reply: &str, test: &[(String, Value)]) -> Result<Option<String>> {
    let scratch = tempfile::tempdir()?;
    // The sandbox grants real paths, and the temporary directory may be reached through a link.
    let dir = scratch.path().canonicalize()?;
    fs::write(dir.join("reply.py"), code(reply)?)?;
    fs::write(dir.join("harness.py"), HARNESS)?;
    let calls: Vec<&str> = test.iter().map(|(call, _)| call.as_str()).collect();

    let policy = policy(&dir);
    let sandbox = hanzo_sandbox::detect();
    let mut cmd = Command::new("python3");
    cmd.args(["-I", "harness.py"])
        .arg(serde_json::to_string(&calls)?)
        .arg(TEST_SECONDS.to_string())
        .current_dir(&dir);
    sandbox.harden(&mut cmd, &policy)?;
    // Set after hardening, which may replace the command and its pipes.
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().context("starting python3")?;
    let pid = child.id().context("python3 has no process id")?;
    sandbox.attach(pid, &policy)?;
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
    let text = String::from_utf8_lossy(&out);
    let values = text
        .trim_end()
        .lines()
        .last()
        .and_then(|line| serde_json::from_str::<Vec<Value>>(line).ok())
        .filter(|values| values.len() == test.len());
    let Some(values) = values else {
        return Ok(Some("the code exited before answering".to_string()));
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
    println!("total {passed}/{}", cases.len());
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
    async fn values_are_compared_outside_the_code() {
        // `run_eval` refuses code cases on a host that cannot isolate them.
        if !isolates() {
            return;
        }
        let one = "def f():\n    return 1";
        assert_eq!(failure(one, "f()", json!(1)).await, None);
        let wrong = failure(one, "f()", json!(2)).await.unwrap();
        assert!(wrong.contains("gave 1, not 2"), "{wrong}");
        // Leaving early is not passing.
        for exit in ["import os\nos._exit(0)", "raise SystemExit(0)"] {
            let why = failure(exit, "1", json!(1)).await;
            assert!(why.is_some(), "{exit}");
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
}
