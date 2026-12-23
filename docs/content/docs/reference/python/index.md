---
title: Python API
description: "The hanzo Python package."
---

The `hanzo` Python package exposes the same engine that powers the `hanzo` CLI.

## Install

One wheel per accelerator. All wheels expose the same `hanzo` module.

| Accelerator | Package |
| --- | --- |
| CPU (or Intel CPU with MKL) | `pip install hanzo` |
| NVIDIA GPU | `pip install hanzo-cuda` |
| Apple Silicon | `pip install hanzo-metal` |
| Intel MKL (pinned) | `pip install hanzo-mkl` |
| macOS Accelerate | `pip install hanzo-accelerate` |

## Pages

| Page | Covers |
| --- | --- |
| [Runner](/docs/reference/python/runner/) | The main entry point. Load a model and send requests. |
| [Which](/docs/reference/python/which/) | Variants that select which kind of model to load. |
| [Requests](/docs/reference/python/requests/) | Request dataclasses passed to Runner methods. |
| [Responses](/docs/reference/python/responses/) | Response and streaming types returned by the engine. |
| [Enums](/docs/reference/python/enums/) | Architecture, dtype, and option enums. |
| [Search](/docs/reference/python/search/) | Types for web-search tool configuration. |
| [AnyMoE](/docs/reference/python/anymoe/) | AnyMoE expert and config types. |
| [Code execution](/docs/reference/python/code-execution/) | Configuration for the built-in Python code executor. |
| [Agent approvals](/docs/reference/python/agent-approvals/) | Request and decision types for agent action approval callbacks. |
| [Files](/docs/reference/python/files/) | First-class output files surfaced from agentic runs. |
| [MCP](/docs/reference/python/mcp/) | MCP client configuration types. |
| [Auto-mapping](/docs/reference/python/automap/) | Hints for automatic device mapping. |

See [Tutorial 3](/docs/tutorials/03-python-sdk/) for a walkthrough and the [Python guides](/docs/guides/python/) for task-oriented recipes.

---

<small>Generated from [`hanzo-pyo3/hanzo.pyi`](https://github.com/hanzoai/engine/blob/master/hanzo-pyo3/hanzo.pyi).</small>
