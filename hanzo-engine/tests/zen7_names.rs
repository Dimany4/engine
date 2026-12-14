//! The Zen 7 standard: the upstream name appears in LICENSE, NOTICE, the provenance manifests,
//! and the files that must match published checkpoints, which keep the base's `config.json`
//! identifiers until vLLM and transformers register Zen 7 (`src/legacy.rs`,
//! `scripts/zen7_convert.py`, the checkpoint qualification workflow).

use std::path::Path;
use std::process::Command;

const ALLOWED: [&str; 9] = [
    "LICENSE",
    "LICENSE-APACHE",
    "NOTICE",
    "models/manifests/",
    "hanzo-engine/src/legacy.rs",
    "scripts/zen7_convert.py",
    "scripts/zen7_oracle/",
    ".github/workflows/zenlm-qualify.yml",
    "hanzo-engine/tests/zen7_names.rs",
];

fn spells_base(s: &str) -> bool {
    let s = s.to_ascii_lowercase();
    ["qwen4", "qwen-4", "qwen_4", "qwen 4"]
        .iter()
        .any(|n| s.contains(n))
}

#[test]
fn no_upstream_name_outside_attribution_and_legacy_matching() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let listed = Command::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(root)
        .output()
        .expect("git ls-files");
    assert!(listed.status.success(), "git ls-files failed");
    let mut hits = Vec::new();
    for rel in String::from_utf8(listed.stdout)
        .unwrap()
        .split('\0')
        .filter(|r| !r.is_empty())
    {
        if ALLOWED
            .iter()
            .any(|a| rel == *a || (a.ends_with('/') && rel.starts_with(a)))
        {
            continue;
        }
        if spells_base(rel) {
            hits.push(format!("{rel}: file name"));
        }
        // Symlinks and deleted paths read as errors and are skipped; binary files are not text.
        if let Ok(text) = std::fs::read_to_string(root.join(rel)) {
            for (i, line) in text.lines().enumerate() {
                if spells_base(line) {
                    hits.push(format!("{rel}:{}", i + 1));
                }
            }
        }
    }
    assert!(
        hits.is_empty(),
        "upstream name remains:\n{}",
        hits.join("\n")
    );
}
