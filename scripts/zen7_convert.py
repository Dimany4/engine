#!/usr/bin/env python3
"""Convert a published Zen 7 checkpoint directory to the Zen 7 standard (docs/zen7.md).

    python3 scripts/zen7_convert.py SRC DST [--rename-code] [--flip-config]

Weights are never touched: large files are symlinked, every other file is copied or rewritten.

  (default)       prose only (never URLs, repo ids or code): README*.md and chat_template.jinja comments. Provenance manifests are untouched.
  --rename-code   `*_<base>.py` -> `zen7_*.py`, `Zen7*` tokenizer/processor classes, `auto_map`,
                  `tokenizer_class`, `processor_class`. Needs `trust_remote_code` consumers to
                  resolve `auto_map`, which they do.
  --flip-config   `config.json` model_type / architectures (+ nested) become `zen7` /
                  `Zen7ForCausalLM`. Breaks every consumer that selects its model class from
                  those keys until it registers Zen 7 (docs/zen7.md, "Future").

This file is one of two that spell the base's names, because converting needs them
(the other is hanzo-engine/src/legacy.rs).
"""
import argparse
import io
import json
import re
import shutil
import sys
import tokenize
from pathlib import Path

MODIFIED = "# Modified by Hanzo AI, Inc. and Zoo Labs Foundation. Original distributed under Apache-2.0.\n"
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".model")
CODE_FILES = {
    "encoding_qwen4.py": "encoding_zen7.py",
    "tokenization_qwen4.py": "tokenization_zen7.py",
    "processing_qwen4.py": "processing_zen7.py",
    "qwen4_detector.py": "zen7_detector.py",
    "test_tokenization_qwen4.py": "test_tokenization_zen7.py",
}
# Identifiers first, then the module names, then prose.
CODE_SUBS = [
    ("Qwen4VLProcessor", "Zen7Processor"),
    ("Qwen4ChatEncoder", "Zen7ChatEncoder"),
    ("Qwen4Tokenizer", "Zen7Tokenizer"),
    ("Qwen4Detector", "Zen7Detector"),
    ("qwen4_detector", "zen7_detector"),
    ("encoding_qwen4", "encoding_zen7"),
    ("tokenization_qwen4", "tokenization_zen7"),
    ("processing_qwen4", "processing_zen7"),
    ("Tokenizer-Qwen4", "Tokenizer-Zen7"),
]
PROSE_SUBS = [("Qwen3.8 BPE", "Zen 7 BPE"), ("Qwen4's", "Zen 7's"), ("Qwen4", "Zen 7"), ("qwen4", "zen7")]
CONFIG_KEYS = {
    "model_type": {"qwen4_moe": "zen7", "qwen4_moe_text": "zen7_text", "qwen4_moe_vision": "zen7_vision"},
}


def sub(text, pairs):
    for a, b in pairs:
        text = text.replace(a, b)
    return text


# URLs, repo ids and the names of code files that are not renamed in this run.
URL = re.compile(r"https?://\S+|\b[\w.-]+/Qwen4[\w.-]*|\b\w*qwen4\w*\.py\b", re.I)


def prose(text):
    """PROSE_SUBS outside URLs and repo ids."""
    text = text.replace("Qwen/Qwen4-35B-A3B", "zenlm/zen7-35b-a3b")
    out, last = [], 0
    for m in URL.finditer(text):
        out.append(sub(text[last:m.start()], PROSE_SUBS))
        out.append(m.group())
        last = m.end()
    out.append(sub(text[last:], PROSE_SUBS))
    return "".join(out)


def prose_py(text):
    """PROSE_SUBS in comments and strings of a Python file; identifiers are CODE_SUBS' job."""
    lines = text.splitlines(keepends=True)
    edits = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING) and tok.start[0] == tok.end[0]:
            edits.append((tok.start, tok.end))
        elif tok.type == tokenize.STRING:  # multi-line: rewrite the whole span by lines
            edits.append((tok.start, tok.end))
    for (sr, sc), (er, ec) in reversed(edits):
        if sr == er:
            lines[sr - 1] = lines[sr - 1][:sc] + prose(lines[sr - 1][sc:ec]) + lines[sr - 1][ec:]
        else:
            lines[sr - 1] = lines[sr - 1][:sc] + prose(lines[sr - 1][sc:])
            for i in range(sr, er - 1):
                lines[i] = prose(lines[i])
            lines[er - 1] = prose(lines[er - 1][:ec]) + lines[er - 1][ec:]
    return "".join(lines)


def prose_jinja(text):
    """PROSE_SUBS inside `{# ... #}` comments only."""
    return re.sub(r"\{#.*?#\}", lambda m: prose(m.group()), text, flags=re.S)


def flip_config(cfg):
    cfg["architectures"] = ["Zen7ForCausalLM"]
    for node in (cfg, cfg.get("text_config", {}), cfg.get("vision_config", {})):
        mt = node.get("model_type")
        if mt in CONFIG_KEYS["model_type"]:
            node["model_type"] = CONFIG_KEYS["model_type"][mt]
    rel = cfg.get("zen7_release")
    if rel:
        rel["architecture"] = "Zen7ForCausalLM"
        rel.pop("compatible_architecture", None)
    return cfg


def convert(src: Path, dst: Path, rename_code: bool, flip: bool):
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        if {".git", ".cache"} & set(rel.parts):
            continue
        name = f.name
        # Attribution files keep the base's name by design.
        if name in ("LICENSE", "NOTICE") or name.endswith(WEIGHT_SUFFIXES):
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(WEIGHT_SUFFIXES):
                out.symlink_to(f.resolve())
            else:
                shutil.copy2(f, out)
            continue
        raw = f.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            out.write_bytes(raw)
            continue
        if name.endswith(".py"):
            if rename_code:
                text = prose_py(sub(text, CODE_SUBS))
                if not text.startswith(MODIFIED):
                    text = MODIFIED + text
                out = out.with_name(CODE_FILES.get(name, name))
        elif name.endswith(".md"):
            text = prose(sub(text, CODE_SUBS if rename_code else []))
        elif name.endswith(".jinja"):
            text = prose_jinja(sub(text, CODE_SUBS if rename_code else []))
        elif name == "config.json":
            if flip:
                text = json.dumps(flip_config(json.loads(text)), indent=2, ensure_ascii=False) + "\n"
        elif rename_code and name in (
            "tokenizer_config.json", "processor_config.json",
            "preprocessor_config.json", "video_preprocessor_config.json",
        ):
            text = sub(text, CODE_SUBS)
        # Bytes in, bytes out: no newline translation, so untouched files stay byte-identical.
        out.write_bytes(text.encode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--rename-code", action="store_true")
    ap.add_argument("--flip-config", action="store_true")
    a = ap.parse_args()
    if a.dst.exists() and any(a.dst.iterdir()):
        sys.exit(f"{a.dst} is not empty")
    convert(a.src, a.dst, a.rename_code, a.flip_config)


if __name__ == "__main__":
    main()
