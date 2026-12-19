#!/usr/bin/env python3
"""One Zen 7 research turn per Science Ledger lease on a Linux user slice.

Submit a research.tick with max_compute_seconds=600, sync_cloud=true and command
    cd /path/to/feature-worktree && ZEN7_WORKTREE="$PWD" bash scripts/run_zen7_harness.sh

CAMPAIGN_FILE defaults to $LEDGER_DIR/zen7_harness_campaign.json. Set ZEN7_OBJECTIVE
to select a non-protected objective. Without ZEN7_WORKTREE the installed harness's
zen7_harness_state.env supplies the worktree, branch and optional cloud session.

The default turn inspects source. Set ZEN7_SOURCE to a tracked path to analyze
its first 80 lines without model tools. This mode cannot make edits or dispatch.
To allow an edit and queue verification in a tool-enabled turn, supply
ZEN7_VERIFY_COMMAND from trusted operator configuration. It runs on the same host
in a separate research.bench activity. The parent records the child ID and exits.
Only the child's terminal receipt can establish a verification result.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile

AGENT_SECONDS = 420
RPC_SECONDS = 15
FIELDS = ("hypothesis", "path", "source_line")
SCHEMA = {
    "type": "object",
    "properties": {
        **{name: {"type": "string"} for name in FIELDS},
        "result": {"type": "string", "enum": ["observed", "ready", "blocked"]},
    },
    "required": [*FIELDS, "result"],
    "additionalProperties": False,
}


class Failure(Exception):
    def __init__(self, reason, code=1):
        super().__init__(reason)
        self.code = code


def run(*args, timeout=RPC_SECONDS, raw=False):
    env = dict(os.environ)
    env.pop("ZEN7_VERIFY_COMMAND", None)
    try:
        p = subprocess.run(["timeout", "--kill-after=5s", f"{timeout}s", *args],
                           capture_output=True, stdin=subprocess.DEVNULL, env=env)
    except OSError as exc:
        raise Failure(f"cannot start {args[0]}") from exc
    if p.returncode:
        detail = (p.stderr + p.stdout).decode(errors="replace")
        reason = f"{args[0]} {args[1]} failed"
        if p.returncode in (124, 137):
            reason = f"{args[0]} timed out"
        elif "active credit pool restrictions" in detail:
            reason = "Zen 7 gateway 404, no eligible endpoint in the active credit pool"
        elif "request failed with status 404" in detail:
            reason = "Zen 7 gateway 404"
        elif "step budget ceiling exceeded" in detail:
            reason = "Hanzo Gen step budget exhausted"
        raise Failure(reason, p.returncode if p.returncode > 0 else 128 - p.returncode)
    return p.stdout if raw else p.stdout.decode().strip()


def settings(ledger):
    cfg = dict(os.environ)
    if not cfg.get("ZEN7_WORKTREE"):
        state = ledger / "zen7_harness_state.env"
        for line in state.read_text().splitlines():
            key, _, val = line.partition("=")
            if key in ("ZEN7_WORKTREE", "ZEN7_BRANCH", "ZEN7_CLOUD_SESSION_ID"):
                cfg.setdefault(key, val.strip().strip("'\""))
    return cfg


def check_control(session):
    if not session:
        return
    # The control API returns at most 200 commands in ascending order.
    cursor, paused = 0, False
    while True:
        page = json.loads(run("hanzo", "agent", "sessions", "control", session,
                              "--after", str(cursor), "-o", "json"))
        for event in page["commands"]:
            command = event["command"]
            if command in ("stop", "cancel"):
                raise Failure(command, 130)
            if command in ("pause", "resume"):
                paused = command == "pause"
        if len(page["commands"]) < 200:
            break
        if page["cursor"] <= cursor:
            raise Failure("control cursor did not advance")
        cursor = page["cursor"]
    if paused:
        raise Failure("pause", 130)


def source_lines(name):
    path = Path(name)
    if path.is_absolute() or not path.resolve().is_relative_to(Path.cwd()) or path.is_symlink():
        raise Failure("source outside worktree")
    run("git", "--literal-pathspecs", "ls-files", "--error-unmatch", "--", str(path))
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise Failure("expected a small tracked source file")
    return path.read_text().splitlines()


def final_observation(response):
    # Native headless Gen puts progress on stderr. Only a linked session's
    # resume command may follow the one schema-validated JSON object.
    text = re.sub(r"\nhanzo --resume [A-Za-z0-9_-]+\Z", "", response.strip()).rstrip()
    try:
        return json.loads(text)
    except ValueError as exc:
        raise Failure("missing or malformed final observation") from exc


def ask(ledger, objective, edit, source=None):
    scope = ("You may make one minimal edit to a tracked source file if supported by evidence."
             if edit else "Read-only investigation. Do not edit anything.")
    prompt = f"""One Zen 7 research turn in the current engine worktree.
Use Hanzo Gen tools for at most eight targeted source inspections. Stay inside the checkout.
Avoid recursive searches of dependencies. Quote one unique nonempty line of tracked source
and its relative path, and state a falsifiable hypothesis. {scope}
Do not commit, push, run builds, benchmarks or tests, or call dispatch, tick or loop.
The parent owns the serialized GPU lease and handles all verification after this turn.
Return observed for a finding, ready for verification or blocked for an incomplete turn.
Campaign objective: {json.dumps(objective)}"""
    # Initializing learning would dirty a clean checkout with project metadata.
    initialized = all(Path(".hanzo", name).is_file() for name in ("project.toml", ".gitignore"))
    flags = ["--learn" if initialized else "--no-learn"]
    if source:
        if edit:
            raise Failure("source-only inspection cannot request edits")
        excerpt = "\n".join(source_lines(source)[:80])[:8192]
        flags = ["--no-tools", "--no-mcp", "--no-learn"]
        prompt = f"""Investigate this objective: {json.dumps(objective)}
Read only the source data below. Return a JSON object with result "observed",
path {json.dumps(source)}, source_line copied exactly from one unique nonempty
code line in the excerpt, and hypothesis stating a falsifiable performance
hypothesis. Do not report a measured result. Source data follows:
{excerpt}"""
    with tempfile.TemporaryDirectory(dir=ledger) as tmp:
        schema = Path(tmp) / "result.json"
        schema.write_text(json.dumps(SCHEMA))
        response = run("hanzo", "dev", "--no-daemon", "--dev", "--model", "zen7", "--metered",
                       "--link", *flags, "--effort", "high", "--profile", "minimal",
                       "--output-schema", str(schema), prompt, timeout=AGENT_SECONDS)
    result = final_observation(response)
    if not isinstance(result, dict) or result.get("result") not in ("observed", "ready"):
        raise Failure("incomplete research turn")
    if any(not isinstance(result.get(k), str) or not result[k].strip() for k in FIELDS):
        raise Failure("missing research evidence")
    if source and (result["path"] != source or result["source_line"].strip() not in
                   [line.strip() for line in excerpt.splitlines()]):
        raise Failure("evidence outside source excerpt")
    path = Path(result["path"])
    lines = source_lines(path)
    matches = [n for n, line in enumerate(lines, 1) if line.strip() == result["source_line"].strip()]
    if len(matches) != 1:
        raise Failure("source evidence mismatch")
    return {"path": str(path), "line": matches[0],
            "hypothesis": result["hypothesis"], "result": result["result"]}


def queue_verification(command, revision, diff_sha, study):
    # Recheck the source after the lease changes hands. Never run text returned by the model.
    guard = (f"cd {shlex.quote(str(Path.cwd()))} && "
             f'test "$(git rev-parse HEAD)" = {revision} && '
             'untracked=$(git ls-files --others --exclude-standard) && test -z "$untracked" && '
             "digest=$(bash -o pipefail -c 'git diff --binary --no-ext-diff HEAD | sha256sum') && "
             f'test "$digest" = "{diff_sha}  -" || exit 1')
    payload = {"command": guard + "\n" + command, "sandbox": "workspace",
               "study_id": study, "sync_cloud": True}
    receipt = json.loads(run("hanzo-research", "dispatch", "--target", socket.gethostname(),
                             "--namespace", "gpu-jobs", "--type", "research.bench",
                             "--command", json.dumps(payload)))
    status = str(receipt.get("status", "")).upper().removeprefix("ACTIVITY_TASK_STATE_")
    if not receipt.get("id") or status not in ("SCHEDULED", "STARTED", "RUNNING"):
        raise Failure("verification dispatch rejected")
    return receipt["id"]


def turn(cfg, ledger):
    os.chdir(cfg["ZEN7_WORKTREE"])
    branch = run("git", "branch", "--show-current")
    if not branch or branch in ("main", "master") or branch != cfg.get("ZEN7_BRANCH", branch):
        raise Failure("expected the designated feature branch")
    if run("git", "status", "--porcelain"):
        raise Failure("expected a clean research worktree")
    revision = run("git", "rev-parse", "HEAD")
    campaign = Path(cfg.get("CAMPAIGN_FILE", ledger / "zen7_harness_campaign.json"))
    run("hanzo-research", "controller", "validate", "--dir", str(ledger), "--campaign", str(campaign))
    manifest = json.loads(campaign.read_text())
    objective = next((o for o in manifest["objectives"] if not o.get("protected")
                      and o["id"] == cfg.get("ZEN7_OBJECTIVE", o["id"])), None)
    if not objective:
        raise Failure("no matching open objective")
    session = cfg.get("ZEN7_CLOUD_SESSION_ID")
    check_control(session)
    verify = cfg.get("ZEN7_VERIFY_COMMAND", "").strip()
    evidence = ask(ledger, objective, bool(verify), cfg.get("ZEN7_SOURCE"))
    check_control(session)
    if revision != run("git", "rev-parse", "HEAD") or branch != run("git", "branch", "--show-current"):
        raise Failure("worktree revision changed")
    if run("git", "ls-files", "--others", "--exclude-standard"):
        raise Failure("unexpected untracked files")
    if run("git", "diff", "--name-only", "--no-renames", "-z", "HEAD", raw=True).count(b"\0") > 1:
        raise Failure("turn changed more than one tracked path")
    run("git", "diff", "--check", "HEAD")
    diff = run("git", "diff", "--binary", "--no-ext-diff", "HEAD", raw=True)
    if diff and (not verify or evidence["result"] != "ready"):
        raise Failure("unverified changes in research worktree")
    if verify and evidence["result"] != "ready":
        raise Failure("turn did not reach verification")
    diff_sha = hashlib.sha256(diff).hexdigest()
    record = dict(evidence, git_sha=revision, diff_sha256=diff_sha, objective=objective["id"],
                  campaign=manifest["campaign"], model="zen7", effort="high", harness="hanzo-gen",
                  host=socket.gethostname(), verification="not_run", answered=1)
    sync = json.loads(run("hanzo-research", "sync", "--dir", str(ledger)))
    if not isinstance(sync, list) or any(r.get("status") != "synced_verified" or
                                         not r.get("readback_verified") for r in sync):
        raise Failure("ledger sync incomplete")
    if verify:
        job = queue_verification(verify, revision, diff_sha, objective["study"])
        record.update(verification="queued", job_id=job)
    return record


def main():
    ledger = Path(os.getenv("LEDGER_DIR", "~/.hanzo/research")).expanduser().resolve()
    session = None
    try:
        cfg = settings(ledger)
        session = cfg.get("ZEN7_CLOUD_SESSION_ID")
        record = turn(cfg, ledger)
        if session:
            try:
                run("hanzo", "agent", "sessions", "update", session, "--status",
                    "paused" if "job_id" in record else "done")
            except Failure:
                # Retrying a finished turn could repeat a paid request and enqueue a second child.
                record["warning"] = "session update failed"
                print(record["warning"], file=sys.stderr)
        # hanzod returns only explicitly marked JSON objects of at most 4096 bytes.
        # The full record stays in the Science Ledger execution log.
        summary = {k: v for k, v in record.items() if k != "hypothesis"}
        print("HANZO_RESULT:" + json.dumps(summary, separators=(",", ":")))
        print(json.dumps(record), flush=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, Failure) as exc:
        reason = str(exc) if isinstance(exc, Failure) else "invalid harness configuration or response"
        print(json.dumps({"error": reason, "answered": 0}), file=sys.stderr)
        if session:
            status = {"pause": "paused", "stop": "stopped", "cancel": "stopped"}.get(reason, "error")
            try:
                run("hanzo", "agent", "sessions", "update", session, "--status", status, "--error", reason)
            except Failure:
                print("session update failed", file=sys.stderr)
        return exc.code if isinstance(exc, Failure) else 1


if __name__ == "__main__":
    sys.exit(main())
