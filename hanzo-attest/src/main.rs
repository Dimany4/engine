//! `hanzo-attest verify RESPONSE --key KEY --log FILE --head FILE [--request FILE]
//! [--base-model-sha256 HEX] [--tokenizer-sha256 HEX]`
//!
//! RESPONSE is a finished JSON body or a captured SSE stream. KEY is the node's base64 public
//! key. FILE of `--log` is what `GET /v1/learning/attest/log` answered, FILE of `--head` what
//! `GET /v1/learning/attest/head` answered. Prints `ok REQUEST_ID` and exits 0, or prints why
//! not and exits 1.

use std::{fs, process::ExitCode};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use hanzo_attest::{verify_body, verify_log, verify_stream, Expect};
use serde_json::Value;

const USAGE: &str = "usage: hanzo-attest verify RESPONSE --key KEY --log FILE --head FILE [--request FILE] [--base-model-sha256 HEX] [--tokenizer-sha256 HEX]";

fn main() -> ExitCode {
    match run() {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

fn json(path: &str) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
}

fn run() -> Result<String, String> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some("verify") {
        return Err(USAGE.into());
    }
    let response = args.next().ok_or(USAGE)?;
    let (mut key, mut log, mut head, mut request, mut base, mut tokenizer) =
        (None, None, None, None, None, None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--key" => key = Some(value),
            "--log" => log = Some(value),
            "--head" => head = Some(value),
            "--request" => request = Some(value),
            "--base-model-sha256" => base = Some(value),
            "--tokenizer-sha256" => tokenizer = Some(value),
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    let key = fs::read_to_string(key.ok_or("--key is required")?).map_err(|e| e.to_string())?;
    let key = STANDARD
        .decode(key.trim())
        .map_err(|e| format!("--key is not base64: {e}"))?;
    let log = json(&log.ok_or("--log is required")?)?;
    let head = json(&head.ok_or("--head is required")?)?;
    let entries = log
        .get("entries")
        .and_then(Value::as_array)
        .ok_or("--log has no entries")?;
    let request = request
        .map(fs::read)
        .transpose()
        .map_err(|e| e.to_string())?;
    let expect = Expect {
        base_model_sha256: base.as_deref(),
        tokenizer_sha256: tokenizer.as_deref(),
        request: request.as_deref(),
    };
    let text = fs::read_to_string(&response).map_err(|e| format!("{response}: {e}"))?;
    let record = match serde_json::from_str::<Value>(&text) {
        Ok(body) => verify_body(&body, &expect),
        Err(_) => verify_stream(&events(&text)?, &expect),
    }
    .map_err(|e| e.code().to_string())?;
    verify_log(&record, entries, &head, &key).map_err(|e| e.code().to_string())?;
    Ok(format!("ok {}", record.request_id))
}

/// The `data:` payloads of a captured stream, `[DONE]` left out.
fn events(stream: &str) -> Result<Vec<Value>, String> {
    stream
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).map_err(|e| format!("bad event: {e}")))
        .collect()
}
