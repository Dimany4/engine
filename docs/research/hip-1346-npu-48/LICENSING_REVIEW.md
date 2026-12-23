# Licensing review — bounty #48 (HIP-1346)

Status: **review note**, not legal advice. Vendor SDK terms must be re-verified
against the exact SDK version installed on the device/build machine before any
redistribution or shipping decision. This pull request vendors **no** vendor SDK
code or binaries; it contains independent (MIT OR Apache-2.0) documentation,
Python harnesses and a Swift Core ML driver source.

## 1. Components in scope

| Component | License / terms (reviewed 2026-12-23) | Redistribution in Hanzo repo / binaries | Obligations / risks | Decision for this PR |
|---|---|---|---|---|
| **Hanzo Engine** (existing repo) | `LICENSE` MIT (original author first, then Hanzo AI, Inc.) + `LICENSE-APACHE` + `NOTICE` for vendored GPU kernels (per `LLM.md`) | Repo code | Keep `LICENSE`, `LICENSE-APACHE`, `NOTICE`; new code here is MIT OR Apache-2.0 with SPDX headers | Independent code only; no existing license files changed |
| **Apple Core ML framework / iOS SDK** | Proprietary Apple SDK frameworks distributed under the Xcode / Apple Developer Program License Agreement; runtime ships with iOS/macOS. Not open source, not redistributable as standalone SDK | Do **not** vendor binaries or headers. `scripts/ios/NpuBench.swift` imports system `CoreML`/`Foundation` and is built by the user in Xcode | Apple Developer Program / App Store terms apply to apps using Core ML; model compilation is device/build-machine local; no reverse engineering of framework; verify deployment-target terms when shipping | OK as a user-run device driver source; no Apple code vendored |
| **coremltools** (optional conversion tooling, not used on this host) | BSD-3-Clause (Apple `coremltools` repository). Used only to emit `.mlpackage`/MIL on the build machine if added later | Not vendored; optional build-time tool | If vendor code is copied: retain BSD-3-Clause copyright/license notice; do not imply endorsement | Not a dependency of this PR; add attribution in `NOTICE` only if source is vendored |
| **Qualcomm QNN SDK (QAIRT / AI Engine Direct)** | Proprietary Qualcomm license; requires download and acceptance of Qualcomm terms. Runtime libraries are not freely redistributable; deployment on Snapdragon may require a separate Qualcomm commercial/developer agreement | Do **not** commit SDK headers, `.so`/`.dll`, QNN context binaries built with the SDK, or generated wrapper code. `EXPORT_PATH_SPEC.md` only specifies the interface | Legal review before linking or shipping; users must obtain QNN SDK themselves; generated QNN context/model artifacts may be subject to Qualcomm terms; ExecuTorch QNN backend links against QNN SDK at build time | Spec only; no QNN SDK code or binaries in this PR; Snapdragon run remains blocked on device + license acceptance |
| **ExecuTorch** (PyTorch / Meta) | BSD-3-Clause (ExecuTorch repository); QNN backend source is BSD-3-Clause but its use requires the Qualcomm QNN SDK under Qualcomm terms | No ExecuTorch code vendored here. If the exporter/partitioner vendors ExecuTorch source, retain BSD-3-Clause copyright + license + disclaimer in `NOTICE` | Attribution notice required if redistributing source or binaries; QNN backend binaries inherit Qualcomm runtime restrictions | Spec only; no vendoring; attribution template recorded in `NOTICE` if later vendored |
| **T-MAN (arXiv 2511.11248)** | **Study-only reference** (no license for code/weights reuse was granted; arXiv paper distribution is not a code license) | No code, data, weights or tables copied | Independent clean-room implementation required; cite paper only; do not copy equations/figures/implementation wholesale | Study-only; this PR contains no T-MAN code or data |
| **GGML / Hanzo ternary codec constants** (`TQ1_0`, `TQ2_0`, `PTQ1_0`, `PQ2_0`, `1.58-bit`) | Already part of the existing Hanzo stack (`hanzo-quant`/`hanzo-ml` conventions, documented in repo tests/docs). No new third-party code imported | Existing repo licensing applies | Keep existing notices; factual format sizes (54 B/256 etc.) are not copyrightable | Referenced from repo comments/tests only |
| **Model weights (shared 4B/9B/27B matrix, Zen checkpoints)** | Per-checkpoint license gates (`hanzo_engine::zen` catalog requires MIT/Apache-2.0 gate per `LLM.md`); user-provided weights retain their own licenses | No weights committed in this PR | Device runs must record model license/hash; do not redistribute restricted checkpoints | No model weights in this PR |
| **New files in this PR** (`docs/research/hip-1346-npu-48/*`, `scripts/npu_export_prereg.py`, `scripts/iphone_npu_bench.py`, `scripts/ios/NpuBench.swift`, `scripts/ios/README.md`) | MIT OR Apache-2.0 (SPDX headers on code files), matching the workspace license | Yes, part of Hanzo Engine | No third-party code; independent implementation | Approved for merge |

## 2. Checked-in / not-checked-in boundary

- **Checked in**: independent docs (pre-registration, export spec, this review),
  stdlib-only Python harness/orchestrator, Swift source that imports only system
  Apple frameworks, README instructions, generated host artifacts
  (`raw_results.json`, `scorecard.md`).
- **Not checked in**: Core ML `.mlpackage`/`.mlmodelc`, QNN SDK headers/libs,
  QNN context binaries, ExecuTorch binaries/source, `coremltools` wheels,
  model weights, T-MAN code/data, device energy exports.
- **On-device path**: the user builds the Swift driver locally with Xcode and
  supplies model/prompt files; the user accepts Apple's license terms by using
  the iOS SDK. A Snapdragon run requires the user to obtain and accept the
  Qualcomm QNN SDK license independently.

## 3. Required attribution text if ExecuTorch or coremltools source is later vendored

- ExecuTorch: retain the BSD-3-Clause copyright notice, conditions and
  disclaimer in `NOTICE` (and in source headers where applicable).
- coremltools: retain the BSD-3-Clause copyright notice, conditions and
  disclaimer in `NOTICE` (if tools or code are vendored).
- QNN SDK: follow Qualcomm's license agreement; do not add its files to this
  repository or to open-source release artifacts without a separate review.
- T-MAN: citation only; no code reuse.
