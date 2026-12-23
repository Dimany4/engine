---
title: Guides
description: Task-oriented recipes for things you want to do.
---

Guides answer "how do I..." questions. They assume hanzo is installed. Otherwise, start with the [Tutorials](/docs/tutorials/).

## Choose by task

| If you need to... | Start here |
|---|---|
| Install for a specific platform or deployment target | [Install and deploy](/docs/guides/install/) |
| Run an HTTP server or web UI | [Serve models](/docs/guides/serve/) |
| Reduce memory use or improve throughput | [Performance](/docs/guides/perf/) |
| Add tools, search, code execution, or MCP | [Build agents](/docs/guides/agents/) |
| Use the Python package | [Python SDK](/docs/guides/python/) |
| Use the Rust crate | [Rust SDK](/docs/guides/rust/) |
| Work with vision, speech, image generation, or embeddings | [Model types](/docs/guides/models/) |
| Change model behavior or load adapters | [Customize](/docs/guides/customize/) |

## Guide sections

- [Install and deploy](/docs/guides/install/): platform-specific install steps, Docker images, and pre-production checks.
- [Serve models](/docs/guides/serve/): HTTP server configuration, multi-model serving, the web UI, and the OpenAI Responses API surface.
- [Performance](/docs/guides/perf/): quantization selection, the `tune` command, Flash and Paged attention, and multi-GPU or multi-machine splits.
- [Build agents](/docs/guides/agents/): tool calling, code execution, web search, MCP, and persistent sessions.
- [Python SDK](/docs/guides/python/): streaming completions, image and video input, and the multi-turn session API.
- [Rust SDK](/docs/guides/rust/): streaming and embedding hanzo in an Axum application.
- [Model types](/docs/guides/models/): vision input, image generation, speech, and embedding models.
- [Customize](/docs/guides/customize/): LoRA adapters, AnyMoE, MatFormer, sampling parameters, and TOML config.
