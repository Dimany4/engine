---
title: Install
description: Platform-specific install steps and source builds.
---

## Quick install

```bash
npm i -g hanzo                    # or, on macOS/Linux: curl -fsSL https://hanzo.sh | sh
hanzo engine serve <model>
```

The first `hanzo engine` fetches the prebuilt `hanzo-engine` binary (linux amd64/arm64, macOS) and checks its SHA-256. For a CUDA or ROCm build, or any other feature set, use the install script or a source build.

## Install script and source builds

The install script in [Tutorial 1](/docs/tutorials/01-install-and-run/) works on Linux, macOS, and Windows, detects the accelerator, and selects the matching feature flags. For manual installs, specific driver versions, or source builds, use the guides below.

## Install options

| Situation | Guide |
|---|---|
| Linux with an NVIDIA GPU | [Linux with CUDA](/docs/guides/install/linux-cuda/) |
| Apple Silicon Mac | [macOS with Metal](/docs/guides/install/macos-metal/) |
| Windows (native or WSL) | [Windows](/docs/guides/install/windows/) |
| Build from source | [Build from source](/docs/guides/install/from-source/) |

The [cargo features reference](/docs/reference/cargo-features/) maps GPU generations to feature flags. For containerised or production deployment, see the [Deploy guides](/docs/guides/deploy/).

Video input uses FFmpeg at runtime. The install commands and runtime checks are in [Set up video input](/docs/guides/models/video-setup/).
