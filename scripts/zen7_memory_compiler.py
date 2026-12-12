#!/usr/bin/env python3
"""Zen7 Source-Code Memory Compiler (Workstream D).

Inventories authorized Hanzo, Lux, Zoo, and Zen repositories, extracts a four-level
representation:
  - L0: identifiers, symbols, crates/packages, aliases
  - L1: API contracts (structs, traits, classes, functions, signatures)
  - L2: architectural relations (Cargo/go.mod/package.json deps, HIPs/LPs/ZIPs)
  - L3: lossless content-addressed source pointers (`repo@sha:relpath#Lline`)

Hashes L0-L2 cues with Qwen4/Zen7's EXACT GGUF `ple.*` multi-hash constants and tokenizer,
measures collision rates at 100 / 1,000 / 10,000 / 100,000 entries, and emits versioned `.hmem`
files natively mountable by `hanzo-engine`'s `SparseMemoryOverlay` / `MoDE` runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from typing import Any

HMEM_MAGIC = b"HMEM"
HMEM_VERSION = 1

SYMBOL_PATTERNS = {
    ".rs": re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait|type|const|mod)\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
    ".go": re.compile(
        r"^\s*(?:func\s+(?:\([^)]*\)\s+)?|type\s+)([A-Za-z_][A-Za-z0-9_]*)"
    ),
    ".py": re.compile(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ".ts": re.compile(
        r"^\s*(?:export\s+)?(?:async\s+)?(function|class|interface|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
    ".tsx": re.compile(
        r"^\s*(?:export\s+)?(?:async\s+)?(function|class|interface|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
    ".md": re.compile(r"^#{1,2}\s+(.{4,90})$"),
}

SKIP_DIRS = {
    ".git",
    "target",
    "node_modules",
    "dist",
    "build",
    ".next",
    "__pycache__",
    ".venv",
    "venv",
    "vendor",
    ".cache",
}


def read_gguf_ple_hash(gguf_path: Path) -> dict[str, Any]:
    """Read Qwen4/Zen7 exact `ple.*` hash metadata and `per_layer_token_embd.weight` shape."""
    def rstr(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def rval(f, t: int):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if t in fmt:
            sz = struct.calcsize(fmt[t])
            return struct.unpack(fmt[t], f.read(sz))[0]
        if t == 8:
            return rstr(f)
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if cnt > 4096:
                # Skip huge tokenizer arrays quickly
                if et in fmt:
                    f.seek(struct.calcsize(fmt[et]) * cnt, 1)
                elif et == 8:
                    for _ in range(cnt):
                        n = struct.unpack("<Q", f.read(8))[0]
                        f.seek(n, 1)
                else:
                    for _ in range(cnt):
                        rval(f, et)
                return f"<array len={cnt}>"
            return [rval(f, et) for _ in range(cnt)]
        raise ValueError(f"Unknown GGUF value type {t}")

    ple: dict[str, Any] = {}
    with open(gguf_path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Bad magic {magic}"
        for _ in range(n_kv):
            k = rstr(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = rval(f, vt)
            if ".ple." in k or k.startswith("ple."):
                ple[k] = v
        head_width = 160
        total_rows = 0
        for _ in range(n_tensors):
            name = rstr(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            dt, off = struct.unpack("<IQ", f.read(12))
            if name == "per_layer_token_embd.weight":
                head_width = int(dims[0])
                total_rows = int(dims[1])
    # Strip arch prefix (e.g. "zen6.ple.ngram_size" -> "ngram_size")
    norm: dict[str, Any] = {"head_width": head_width, "total_rows": total_rows}
    for k, v in ple.items():
        short = k.split(".ple.", 1)[-1] if ".ple." in k else k.removeprefix("ple.")
        norm[short] = v
    return norm


def ple_hash_rows(ple: dict[str, Any], token_ids: list[int]) -> list[int]:
    """Exact bit-identical port of `hanzo-engine/src/models/ngram.rs::Hash::rows`."""
    eos = int(ple["eos_token_id"])
    heads = int(ple["heads_per_ngram"])
    mult = [int(x) for x in ple["layer_multipliers"]]
    offset = [int(x) for x in ple["head_offsets"]]
    size = [int(x) for x in ple["head_vocab_sizes"]]
    order = len(mult)
    span = order - 1
    seq = [eos] * span + token_ids
    mask64 = (1 << 64) - 1
    rows: list[int] = []
    for t in range(span, len(seq)):
        mixed = (seq[t] * mult[0]) & mask64
        cut = False
        for n in range(2, order + 1):
            back = seq[t + 1 - n]
            tok = eos if cut else back
            mixed ^= (tok * mult[n - 1]) & mask64
            cut = cut or (back == eos)
            for h in range((n - 2) * heads, (n - 1) * heads):
                rows.append((mixed % size[h]) + offset[h])
    return rows


def ple_hash_fingerprint(ple: dict[str, Any]) -> str:
    """Exact bit-identical FNV-1a 64-bit fingerprint matching `ngram.rs::Ngram::ple_hash_fingerprint`."""
    h = 0xCBF29CE484222325
    mask = (1 << 64) - 1

    def mix(b: bytes) -> None:
        nonlocal h
        for byte in b:
            h ^= byte
            h = (h * 0x00000100000001B3) & mask

    mix(struct.pack("<I", int(ple["eos_token_id"])))
    mix(struct.pack("<Q", int(ple["heads_per_ngram"])))
    for m in ple["layer_multipliers"]:
        mix(struct.pack("<Q", int(m)))
    for o in ple["head_offsets"]:
        mix(struct.pack("<Q", int(o)))
    for s in ple["head_vocab_sizes"]:
        mix(struct.pack("<Q", int(s)))
    return f"{h:016x}"


def load_tokenizer(tokenizer_json: Path, allow_fixture_fallback: bool = False):
    """Load exact Qwen4 BPE tokenizer via `tokenizers`.

    Fails closed when `tokenizers` cannot load `tokenizer_json` unless
    `allow_fixture_fallback=True` (explicit fixture-only mode).
    """
    tok_sha256 = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
    try:
        from tokenizers import Tokenizer  # type: ignore

        return ("hf", Tokenizer.from_file(str(tokenizer_json)), tok_sha256)
    except Exception as exc:
        if not allow_fixture_fallback:
            raise RuntimeError(
                f"Failed to load exact HuggingFace BPE tokenizer from {tokenizer_json}: {exc}. "
                "Install `tokenizers` or pass --allow-fixture-tokenizer for non-production fixtures."
            ) from exc
        data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        vocab: dict[str, int] = dict(data.get("model", {}).get("vocab", {}))
        for tok in data.get("added_tokens", []):
            vocab[tok["content"]] = int(tok["id"])
        return ("greedy-fixture", vocab, tok_sha256)


def tokenize_cue(text: str, tok_handle) -> list[int]:
    """Tokenize cue using Qwen4's exact BPE tokenizer (or explicit fixture mode)."""
    mode, obj, _ = tok_handle
    if mode == "hf":
        return list(obj.encode(text, add_special_tokens=False).ids)
    vocab: dict[str, int] = obj
    s = text.replace(" ", "Ġ")
    ids: list[int] = []
    i = 0
    n = len(s)
    max_len = 24
    while i < n:
        matched = None
        for l in range(min(max_len, n - i), 0, -1):
            sub = s[i : i + l]
            tid = vocab.get(sub)
            if tid is not None:
                matched = (tid, l)
                break
        if matched is not None:
            ids.append(matched[0])
            i += matched[1]
        else:
            b = s[i].encode("utf-8")[0]
            ids.append(b)
            i += 1
    return ids


def inventory_and_extract(
    roots: list[tuple[str, Path]], max_entries: int
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Scan all authorized Hanzo/Lux/Zoo/Zen roots with stratified quotas and round-robin merge."""
    repo_counts: dict[str, int] = {}
    per_org: dict[str, list[dict[str, Any]]] = {}
    # Allow up to 40% per org during extraction so smaller orgs (zoo/zen) contribute fully
    # while large orgs (hanzo/lux) fill up to `max_entries`.
    per_org_cap = max(max_entries // 2, 1000)

    for org, root in roots:
        if not root.exists():
            continue
        repos = sorted(
            p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        repo_counts[org] = len(repos)
        org_entries: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for repo in repos:
            if len(org_entries) >= per_org_cap:
                break
            repo_name = f"{org}/{repo.name}"
            for dirpath, dirnames, filenames in os.walk(repo):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
                rel_dir = Path(dirpath).relative_to(repo)
                if len(rel_dir.parts) > 5:
                    dirnames.clear()
                    continue
                for fname in filenames:
                    if len(org_entries) >= per_org_cap:
                        break
                    ext = Path(fname).suffix
                    pat = SYMBOL_PATTERNS.get(ext)
                    if pat is None:
                        continue
                    fpath = Path(dirpath) / fname
                    try:
                        if fpath.stat().st_size > 256_000:
                            continue
                        lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        continue
                    rel_path = str(fpath.relative_to(repo))
                    is_proposal = any(
                        tag in rel_path.lower() for tag in ("hip-", "lp-", "zip-", "/hips/", "/lps/", "/zips/")
                    )
                    for lineno, line in enumerate(lines, 1):
                        m = pat.match(line)
                        if not m:
                            continue
                        if ext == ".md":
                            if not is_proposal and fname.lower() not in ("readme.md", "llm.md"):
                                continue
                            kind = "spec" if is_proposal else "doc"
                            sym = m.group(1).strip()
                        elif ext == ".go":
                            kind = "go_decl"
                            sym = m.group(1)
                        else:
                            kind = m.group(1)
                            sym = m.group(2)
                        key = f"{repo_name}::{sym}"
                        if key in seen_keys or len(sym) < 3:
                            continue
                        seen_keys.add(key)
                        level = (
                            "L2"
                            if is_proposal
                            else (
                                "L1"
                                if kind in ("fn", "struct", "trait", "class", "interface", "go_decl", "def")
                                else "L0"
                            )
                        )
                        org_entries.append(
                            {
                                "org": org,
                                "repo": repo_name,
                                "level": level,
                                "kind": kind,
                                "symbol": sym,
                                # Put qualified symbol at the terminal trigram position so
                                # PLE's 2-gram and 3-gram hashes anchor directly on `repo::sym`.
                                "cue": f"{kind} {repo_name}::{sym}",
                                "l3_ptr": f"{repo_name}:{rel_path}#L{lineno}",
                            }
                        )
                        if len(org_entries) >= per_org_cap:
                            break
        per_org[org] = org_entries

    # Round-robin interleave across orgs so every scale slice (100/1K/10K/100K) covers all orgs
    entries: list[dict[str, Any]] = []
    org_order = [org for org, _ in roots if per_org.get(org)]
    idx = {org: 0 for org in org_order}
    while len(entries) < max_entries:
        progressed = False
        for org in org_order:
            i = idx[org]
            lst = per_org[org]
            if i < len(lst):
                entries.append(lst[i])
                idx[org] = i + 1
                progressed = True
                if len(entries) >= max_entries:
                    break
        if not progressed:
            break
    return repo_counts, entries


def encode_quant_row(vals: list[float], quant: str) -> dict[str, Any]:
    w = len(vals)
    if quant == "F32":
        payload = b"".join(struct.pack("<f", v) for v in vals)
        return {"quant": "F32", "width": w, "scale": 1.0, "payload": list(payload)}
    if quant == "Int8":
        m = max((abs(v) for v in vals), default=0.0)
        scale = m / 127.0 if m > 1e-12 else 1.0
        q = [max(-127, min(127, int(round(v / scale)))) & 0xFF for v in vals]
        return {"quant": "Int8", "width": w, "scale": scale, "payload": q}
    if quant == "Int4":
        m = max((abs(v) for v in vals), default=0.0)
        scale = m / 7.0 if m > 1e-12 else 1.0
        buf = bytearray((w + 1) // 2)
        for i, v in enumerate(vals):
            nib = max(-7, min(7, int(round(v / scale)))) + 8
            if i % 2 == 0:
                buf[i // 2] |= nib & 0x0F
            else:
                buf[i // 2] |= (nib & 0x0F) << 4
        return {"quant": "Int4", "width": w, "scale": scale, "payload": list(buf)}
    raise ValueError(quant)


def measure_scale_and_compile(
    ple: dict[str, Any],
    vocab: dict[str, int],
    entries: list[dict[str, Any]],
    scales: list[int],
    emit_hmem_path: Path | None,
    emit_count: int,
    emit_quant: str,
    collision_policy: str = "reject",
) -> dict[str, Any]:
    num_heads = len(ple["head_vocab_sizes"])
    head_width = int(ple["head_width"])
    results: dict[str, Any] = {}

    for n in scales:
        subset = entries[:n]
        if not subset:
            continue
        t0 = time.perf_counter()
        seen_rows: dict[int, int] = {}
        seen_trigrams: set[tuple[int, ...]] = set()
        seen_sig_tuples: set[tuple[int, ...]] = set()
        entry_collisions = 0
        pure_hash_collisions = 0
        total_head_writes = 0
        head_collisions = 0
        for e in subset:
            toks = tokenize_cue(e["cue"], vocab)
            rows = ple_hash_rows(ple, toks)
            sig = tuple(rows[-num_heads:])
            trigram = tuple(toks[-int(ple["ngram_size"]) :])
            is_new_trigram = trigram not in seen_trigrams
            seen_trigrams.add(trigram)
            if is_new_trigram and sig in seen_sig_tuples:
                pure_hash_collisions += 1
            seen_sig_tuples.add(sig)
            collided_all = True
            for r in sig:
                total_head_writes += 1
                if r in seen_rows:
                    head_collisions += 1
                else:
                    collided_all = False
                seen_rows[r] = seen_rows.get(r, 0) + 1
            if collided_all:
                entry_collisions += 1
        dt = time.perf_counter() - t0
        unique_rows = len(seen_rows)
        results[str(n)] = {
            "entries": len(subset),
            "distinct_terminal_trigrams": len(seen_trigrams),
            "compile_sec": round(dt, 3),
            "unique_ple_rows": unique_rows,
            "total_head_writes": total_head_writes,
            "head_slot_collision_pct": round(100.0 * head_collisions / max(1, total_head_writes), 4),
            "full_multi_hash_entry_collision_pct": round(100.0 * entry_collisions / max(1, len(subset)), 6),
            "pure_hash_collision_pct": round(100.0 * pure_hash_collisions / max(1, len(seen_trigrams)), 6),
            "est_f32_mb": round(unique_rows * (head_width * 4 + 16) / (1024 * 1024), 2),
            "est_int8_mb": round(unique_rows * (head_width + 16) / (1024 * 1024), 2),
            "est_int4_mb": round(unique_rows * (head_width // 2 + 16) / (1024 * 1024), 2),
        }

    # Emit one structural `.hmem` fixture bank natively readable by `MemoryBank::load_hmem`.
    # Enforces an explicit collision policy (`reject` or `average`) — NEVER silently drops entries!
    if emit_hmem_path is not None and entries:
        subset = entries[:emit_count]
        tok_mode, _, tok_sha256 = vocab
        ple_fp = ple_hash_fingerprint(ple)
        sig_owners: dict[tuple[int, ...], str] = {}
        full_sig_conflicts: list[tuple[str, str]] = []
        row_accum: dict[int, list[float]] = {}
        row_counts: dict[int, int] = {}
        sym_index: dict[str, str] = {}
        partial_row_merges = 0

        for e in subset:
            sym_key = f"{e['repo']}::{e['symbol']}"
            toks = tokenize_cue(e["cue"], vocab)
            sig = tuple(ple_hash_rows(ple, toks)[-num_heads:])
            if sig in sig_owners:
                full_sig_conflicts.append((sig_owners[sig], sym_key))
                if collision_policy == "reject":
                    continue
            else:
                sig_owners[sig] = sym_key
            sym_index[sym_key] = e["l3_ptr"]
            # Structural fixture vector (explicitly NOT a solver-fitted factual memory delta;
            # use `scripts/zen7_compile_semantic_bank.py` for real activation-captured semantic banks).
            digest = hashlib.sha256(e["l3_ptr"].encode()).digest()
            vec = [((digest[i % 32] / 127.5) - 1.0) * 0.05 for i in range(head_width)]
            for r in sig:
                if r in row_accum:
                    partial_row_merges += 1
                    acc = row_accum[r]
                    for j in range(head_width):
                        acc[j] += vec[j]
                    row_counts[r] += 1
                else:
                    row_accum[r] = list(vec)
                    row_counts[r] = 1

        if collision_policy == "reject" and full_sig_conflicts:
            sample = "; ".join(f"{a} <-> {b}" for a, b in full_sig_conflicts[:5])
            raise RuntimeError(
                f"Refusing to silently drop {len(full_sig_conflicts)} full-signature colliding entries "
                f"(examples: {sample}). Disambiguate cues, split banks, or pass --collision-policy average."
            )

        rows_map: dict[str, Any] = {}
        for r, acc in row_accum.items():
            cnt = row_counts[r]
            avg = [v / cnt for v in acc] if cnt > 1 else acc
            rows_map[str(r)] = encode_quant_row(avg, emit_quant)

        bank = {
            "bank_id": f"hanzo-ecosystem-fixture-{len(sym_index)}",
            "namespace": "org/hanzo-ecosystem",
            "version": 1,
            "head_width": head_width,
            "quant": emit_quant,
            "gate": {"Constant": {"gain": 1.0}},
            "provenance": {
                "source_repo": "hanzo+lux+zoo+zen",
                "git_commit": "local-workspace-2026-12-12",
                "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "compiler_version": "zen7-memory-compiler/0.2.0",
                "entry_count": len(sym_index),
                "collision_count": partial_row_merges,
                "notes": (
                    f"STRUCTURAL ADDRESSING FIXTURE ONLY (SHA-256 test vectors, collision_policy={collision_policy}, "
                    f"full_sig_conflicts={len(full_sig_conflicts)}, partial_row_merges={partial_row_merges}). "
                    "Not a solver-fitted factual memory bank."
                ),
                "model_arch": "zen6",
                "tokenizer_sha256": tok_sha256,
                "tokenizer_mode": tok_mode,
                "ple_hash_fingerprint": ple_fp,
                "corpus_sha256": hashlib.sha256(
                    "\n".join(sorted(sym_index.values())).encode("utf-8")
                ).hexdigest(),
            },
            "rows": rows_map,
            "symbol_index": sym_index,
            "value_proj_delta": None,
        }
        raw = json.dumps(bank, separators=(",", ":")).encode("utf-8")
        emit_hmem_path.parent.mkdir(parents=True, exist_ok=True)
        with open(emit_hmem_path, "wb") as f:
            f.write(HMEM_MAGIC)
            f.write(struct.pack("<IQ", HMEM_VERSION, len(raw)))
            f.write(raw)
        results["emitted_hmem"] = {
            "path": str(emit_hmem_path),
            "entries": len(sym_index),
            "unique_rows": len(rows_map),
            "quant": emit_quant,
            "collision_policy": collision_policy,
            "full_sig_conflicts": len(full_sig_conflicts),
            "partial_row_merges": partial_row_merges,
            "ple_hash_fingerprint": ple_fp,
            "tokenizer_mode": tok_mode,
            "file_bytes": emit_hmem_path.stat().st_size,
        }

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gguf",
        type=Path,
        default=Path("/data/models/zen7-35b-a3b/Zen7-35B-A3B-PLE-Q8_0.gguf"),
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/data/models/qwen4-35b-a3b/hf-ref/tokenizer-compat/tokenizer.json"),
    )
    ap.add_argument("--allow-fixture-tokenizer", action="store_true")
    ap.add_argument("--collision-policy", choices=["reject", "average"], default="reject")
    ap.add_argument("--max-entries", type=int, default=100_000)
    ap.add_argument("--emit-hmem", type=Path, default=None)
    ap.add_argument("--emit-count", type=int, default=1000)
    ap.add_argument("--emit-quant", choices=["F32", "Int8", "Int4"], default="Int8")
    args = ap.parse_args()

    ple = read_gguf_ple_hash(args.gguf)
    tok = load_tokenizer(args.tokenizer, allow_fixture_fallback=args.allow_fixture_tokenizer)
    roots = [
        ("hanzo", Path("/home/z/work/hanzo")),
        ("lux", Path("/home/z/work/lux")),
        ("zoo", Path("/home/z/work/zoo")),
        ("zen", Path("/home/z/work/zen/repos")),
    ]
    t0 = time.perf_counter()
    repo_counts, entries = inventory_and_extract(roots, args.max_entries)
    extract_s = time.perf_counter() - t0
    level_counts: dict[str, int] = {}
    org_counts: dict[str, int] = {}
    for e in entries:
        level_counts[e["level"]] = level_counts.get(e["level"], 0) + 1
        org_counts[e["org"]] = org_counts.get(e["org"], 0) + 1

    scale_metrics = measure_scale_and_compile(
        ple,
        tok,
        entries,
        [100, 1_000, 10_000, 100_000],
        args.emit_hmem,
        args.emit_count,
        args.emit_quant,
        args.collision_policy,
    )
    out = {
        "tokenizer_mode": tok[0],
        "tokenizer_sha256": tok[2],
        "ple_hash_summary": {
            "ngram_size": ple["ngram_size"],
            "heads_per_ngram": ple["heads_per_ngram"],
            "total_heads": len(ple["head_vocab_sizes"]),
            "head_width": ple["head_width"],
            "total_base_table_rows": ple["total_rows"],
            "ple_hash_fingerprint": ple_hash_fingerprint(ple),
        },
        "repo_inventory": repo_counts,
        "extracted_entries": len(entries),
        "extract_sec": round(extract_s, 2),
        "by_org": org_counts,
        "by_level": level_counts,
        "scale_qualification": scale_metrics,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
