---
title: HTTP API reference
description: Every endpoint, request schema, response schema, and hanzo-specific extension.
sidebar:
  order: 4
---

hanzo implements the OpenAI Chat Completions API, the Responses API, and a few hanzo-specific endpoints. This page lists every path with its request and response shape.

Fields not documented here are either standard OpenAI fields (pass through unchanged) or ignored. hanzo-specific extensions are called out explicitly.

## Core endpoints

### `POST /v1/chat/completions`

Chat completion request.

```json
{
  "model": "default",
  "messages": [ ... ],
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": false,
  "tools": [ ... ],
  "tool_choice": "auto",
  "session_id": "optional-string",
  "web_search_options": { ... },
  "enable_code_execution": false,
  "agent_permission": "auto",
  "max_tool_rounds": 4
}
```

`tools` accepts OpenAI-compatible function tool definitions. hanzo also honors `tools[*].function.strict: true`, which constrains generated tool arguments to the tool's `parameters` JSON Schema. See [strict tool calling](/hanzo/guides/agents/strict-tool-calling/).

Response (non-streaming):

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "default",
  "choices": [ ... ],
  "usage": { ... },
  "session_id": "...",
  "agentic_tool_calls": [ ... ]
}
```

hanzo-specific request fields include `session_id`, `web_search_options`, `enable_code_execution`, `agent_permission`, `max_tool_rounds`, and `files`. The server must be started with the corresponding capabilities, such as `--enable-search` or `--enable-code-execution`.

`agent_permission` accepts `"auto"`, `"ask"`, or `"deny"` and applies to server-executed agent actions: code execution, web search, file tools, registered callbacks, and external tool dispatch. `code_execution_permission` is accepted as a compatibility alias. See [agent permissions](/hanzo/guides/agents/agentic-runtime/#agent-permissions) for the shared behavior across CLI, HTTP, Python, and Rust.

Over HTTP, `"ask"` requires `stream: true`. The stream emits a named `agentic_tool_approval_required` event when an action needs approval, then waits for the app to approve or deny it with `POST /v1/agent/approvals/{approval_id}`. Non-streaming chat requests with `"ask"` return a validation error.

hanzo-specific response fields: `session_id` (string), `agentic_tool_calls` (array of tool-call records from the agentic loop, each with a `file_ids` array), `files` (array of `File` objects produced during the request).

When `stream: true`, the response is Server-Sent Events: unnamed `data:` lines carry chat completion chunks, named `agentic_tool_call_progress` events carry tool-loop milestones, named `agentic_tool_approval_required` events carry pending agent approvals, and named `file_produced` events carry each typed file emitted during the run. Stream terminates with `data: [DONE]`.

Approval event:

```text
event: agentic_tool_approval_required
data: {"approval_id":"appr_abc123","session_id":"...","round":1,"tool":{"source":"built_in","kind":"code_execution","label":"Python code"},"arguments":{"code":"...","outputs":[]}}
```

Resolve the approval:

```http
POST /v1/agent/approvals/{approval_id}
Content-Type: application/json

{"decision":"deny","remember_for_session":false,"message":"Do not run code for this request."}
```

`decision` is `"approve"` or `"deny"`. Set `remember_for_session: true` on an approve response to allow later agent actions in the same `session_id` without another approval event. A deny response may include `message`; that text is returned to the model as the tool result.

Unanswered approvals are denied after five minutes.

The endpoint returns `{"status":"resolved"}` when the waiting tool call was released, `{"status":"queued"}` if the app answered before the runtime started waiting, and `{"status":"not_found"}` for an unknown or expired approval ID.

For app-facing tool timelines, generated media fields, and sessions, see [agentic runtime for apps](/hanzo/guides/agents/agentic-runtime/).

### `POST /v1/messages`

Anthropic-compatible Messages API. It uses the same local model path as Chat
Completions, but request and response bodies follow Anthropic's Messages shape.
See the [Anthropic Messages API guide](/hanzo/guides/serve/anthropic-messages-api/).

```json
{
  "model": "default",
  "max_tokens": 256,
  "system": "You are concise.",
  "messages": [
    {"role": "user", "content": "Hello"}
  ],
  "stream": false,
  "tools": [ ... ],
  "tool_choice": {"type": "auto"},
  "thinking": {"type": "enabled"},
  "response_format": { ... },
  "grammar": null,
  "min_p": 0.05
}
```

Non-streaming response:

```json
{
  "id": "chatcmpl-...",
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "text", "text": "..."}
  ],
  "model": "default",
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {
    "input_tokens": 12,
    "output_tokens": 24
  }
}
```

`stream: true` returns Anthropic-style SSE events: `message_start`,
`content_block_start`, `content_block_delta`, `content_block_stop`,
`message_delta`, `message_stop`, and idle `ping` events. Text deltas use
`text_delta`; separate reasoning streams as `thinking_delta` when available.

The endpoint also accepts Anthropic server-tool declarations:

```json
{
  "tools": [
    {"type": "web_search_20250305", "name": "web_search"},
    {"type": "code_execution_20250825", "name": "code_execution"}
  ],
  "agent_permission": "auto"
}
```

`web_search_*` maps to `web_search_options`; `code_execution_*` maps to
`enable_code_execution`. Server capabilities still apply: start with `--agent`,
`--enable-search`, or `--enable-code-execution` as needed.

The endpoint also routes Hanzo Engine chat extensions for sampling, constraints,
and reasoning: `logit_bias`, `logprobs`, `top_logprobs`, `presence_penalty`,
`frequency_penalty`, `repetition_penalty`, `min_p`, `top_k`, `response_format`,
`grammar`, `dry_multiplier`, `dry_base`, `dry_allowed_length`,
`dry_sequence_breakers`, `enable_thinking`, and `reasoning_effort`.

### `POST /v1/messages/count_tokens`

Anthropic-compatible token counting for the Messages request shape. Response:

```json
{"input_tokens": 42}
```

The count is produced by the loaded model's tokenizer after chat-template
formatting.

### `POST /v1/completions`

Text completion (non-chat). Schema is OpenAI-compatible. Supported hanzo extensions: `top_k`, `min_p`, `repetition_penalty`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_sequence_breakers`, `grammar`, `truncate_sequence`, `cache_salt`. The chat-only fields (`session_id`, `enable_code_execution`, `agent_permission`, `files`, `web_search_options`, `enable_thinking`, `reasoning_effort`, `max_tool_rounds`) have no effect on this endpoint.

### `POST /v1/embeddings`

Embedding request. `input`, `encoding_format` (`"float"` or `"base64"`) supported. `dimensions` returns an error. Extension: `truncate_sequence`.

### `POST /v1/images/generations`

Image generation. Uses `height` and `width` in place of OpenAI's `size`. `response_format` defaults to `"Url"`. See the [image generation guide](/hanzo/guides/models/use-image-generation/).

### `POST /v1/audio/speech`

Text to speech. `model` and `input` supported. `response_format` accepts only `wav` and `pcm`; other OpenAI values return a validation error. `voice`, `speed`, `instructions` are ignored.

### `GET /v1/models`

Lists loaded models.

Response:

```json
{
  "object": "list",
  "data": [
    {
      "id": "default",
      "object": "model",
      "created": 1234567890,
      "owned_by": "local",
      "status": "loaded",
      "tools_available": true,
      "mcp_tools_count": 5,
      "mcp_servers_connected": 1
    }
  ]
}
```

Status values: `loaded`, `unloaded`, `reloading`.

## Responses API

### `POST /v1/responses`

OpenAI Responses API. Schema matches OpenAI's spec. See the [Responses guide](/hanzo/guides/serve/openai-responses-api/) for supported and unsupported fields.

Function tools in Responses requests also accept `strict: true` and use the same strict tool-calling path as Chat Completions.

### `GET /v1/responses/{id}`

Retrieve a response by id. Responses belong to the org in `X-Org-Id` when they were created; this and the two calls below find only the caller's org's responses and answer 404 for any other id.

### `DELETE /v1/responses/{id}`

Delete a response.

### `POST /v1/responses/{id}/cancel`

Cancel a background response.

## Model management

### `POST /v1/models/unload`

Unload a model, freeing its memory.

```json
{ "model_id": "qwen" }
```

Response: `{ "model_id": "qwen", "status": "unloaded" }`.

### `POST /v1/models/reload`

Reload a previously unloaded model.

```json
{ "model_id": "qwen" }
```

Response: `{ "model_id": "qwen", "status": "loaded" }`.

### `POST /v1/models/status`

Query a model's current status.

```json
{ "model_id": "qwen" }
```

### `POST /v1/models/tune`

Launch a tune run.

## Session management

### `GET /v1/sessions/{session_id}`

Export an agentic session. Response is a `SerializedSession` object with messages, tool-call history, images, and videos. Returns 404 if the session does not exist.

### `PUT /v1/sessions/{session_id}`

Import a session. Body is a `SerializedSession` produced by a previous `GET`. Replaces any existing session with the same id.

### `DELETE /v1/sessions/{session_id}`

Delete a session. Always returns 200 whether the session existed or not.

## System

### `GET /health`

Returns 200 when the server is up. Does not verify model load status.

### `GET /v1/learning/identity`

Select the loaded model with `?model=<id>`. The response is measured at load, per model,
from the files the model's loader opened. Nothing is declared, read from the environment, or
taken from a directory shared with another model.

| Field | Value |
| --- | --- |
| `base_model_sha256` | The canonical checkpoint digest: every weight file the loader opened (`.safetensors`, `.gguf`, `.uqff`, `.bin`, `.pt`, `.pth`), `config.json`, `tokenizer.json`, `tokenizer_config.json`, folded by name; the fold adapter manifests pin, equal to the directory scan for a safetensors or gguf checkpoint |
| `weights_sha256`, `weights_scheme` | The weights alone: the bytes of one file (`file`), or the digest of the `<hex>  <name>` manifest of several in path order (`sharded-manifest`) |
| `tokenizer_sha256` | SHA-256 of the tokenizer file; null only when the loader opened none because the tokenizer is inside the weights |
| `config_sha256` | The config files: `config.json`, the sibling `hf_quant_config.json`, `generation_config.json`, and `model.safetensors.index.json` when the checkpoint has one |
| `chat_template_sha256` | SHA-256 of the template the loaded tokenizer renders with, a template override included; null when there is none |
| `quantization` | The in-situ quantization the model serves with, and the layers a topology quantizes, updated by `POST /re_isq`; null when none was applied. A checkpoint quantized before loading says so in its config files |
| `artifacts` | `{role, name, sha256}` of every file the loader opened, the adapter files of the requested SKU or stack, the loader's imatrix, calibration, matformer and LoRA settings, and the state mounted on the engine: `memory_banks`, `lsa`, and the active projects as `project_binding` and `project_delta`, one digest each over every tenant's projects |
| `adapter_sha256` | The adapter files of the requested SKU or stack folded by name; null for a base model. `?model=` of a SKU or `a+b` stack differs from the base, and a part with no measurement is refused |
| `binary_sha256` | SHA-256 of the running engine executable's own image, taken at startup |
| `identity_sha256` | One digest over every measured artifact (files, settings, drafters, unmeasured labels) and the quantization; the run records of this model name it |
| `runtime_state` | What serves beside the model and no digest covers, one `unmeasured:<label>` each (a run record's `runtime_state` names it the same way); empty when all is measured |

The response also carries the model ID, PLE fingerprint, the engine build (`engine_version`,
`git_rev`, and `git_dirty`, whether Git reported tracked changes at build time), and the
project bindings visible to the caller. `git_rev` is `git rev-parse HEAD` of the build
checkout, or the `HANZO_ENGINE_COMMIT` a build without git declared; `provenance.git_rev`
says which (`checkout` or `declared`). `git_rev` and `git_dirty` are null when the build
knew neither.

```sh
curl -fsSG "$HANZO_ENGINE_URL/v1/learning/identity" \
  --data-urlencode "model=$MODEL" | jq '{model_id, base_model_sha256, weights_sha256, quantization, chat_template_sha256}'
```

Every file is opened once, hashed from that open file, and read by the loader through it; one
that changes after it was measured is refused, and weights shared between co-loaded models on a
device are keyed by the measured digest. A file on a filesystem that is not a listed local one
(ext4, xfs, btrfs, zfs, f2fs, tmpfs, overlayfs, and the like; so not NFS, SMB, 9p, virtiofs or
FUSE) is read into memory once; a weights file there, or any file over 1 GiB, fails the load. A model whose loader does not measure (embedding, speech, ASR, diffusion, animation)
answers 409 with code `unmeasured`. To reproduce a run, hash the listed files with SHA-256
and fold them as above. Every text generation also returns `run` inside `usage` and `timings`: `input_ids_sha256` over
the token ids the engine prefilled (after templating and any context it added),
`output_ids_sha256` over the ids it produced, their counts, `sampling_sha256`, `rounds` for the
passes of an agentic request, and `unhashed_input` when image, audio or video input is not
covered. `sampling_sha256` covers the sampler's values, the seed, the grammar and every
`logit_bias` entry. `runtime_state` is absent for a plain run and otherwise lists what shaped it
outside the model identity and the digests: `latent_edit`, `passes` (extra recurrence passes),
`lsa` (sparse attention), `logits_processor` (a processor with no description),
`unseeded_sampling` (a sampled pick with no seed) and `unmeasured:<label>` (AnyMoE experts, a
drafter, pickle weights or a GGUF-format imatrix the engine could not hash). The record also
names what it ran under: `identity_sha256`, `mounted_sha256` (every adapter mounted), `adapter`,
`delta`, `memory` and `drafter`; each is absent when the run used none. The identity and the
mounted adapters are taken again when the run is recorded, and a requantization or a mount
since admission shows as `<admitted>+<now>`. The choices of one pass fold under `hanzo/run/fold/v1`; the
rounds of one request chain under `hanzo/run/rounds/v1`.

This endpoint describes the model at lookup time. Record generation
settings and per-request execution counters separately; the executable is `binary_sha256`.

`POST /v1/chat/completions` states who served the request in a top-level `served_identity`:
`{"engine":{"checkpoint_sha256":"<64 hex>","adapter_sha256":"<64 hex>","binary_sha256":"<64 hex>"}}`.
Each key is the field of `GET /v1/learning/identity?model=<id>` it is named for, for the model that
answered: `base_model_sha256`, `adapter_sha256` (only when a registered adapter SKU or `+` stack
served it) and `binary_sha256` (only when the executable could be read). A model the engine cannot
measure (409 `unmeasured` above) has no checkpoint, and the response has no `served_identity`. A
finished body carries the key at the top level; a stream carries it on the chunk that carries the
usage and, with `stream_options.include_usage`, on the usage chunk after it.

### `GET /v1/system/info`

Returns system information (OS, memory, GPUs, hanzo version).

### `POST /v1/system/doctor`

Returns a diagnostic report equivalent to `hanzo doctor` output.

### `POST /re_isq`

Re-apply ISQ to the loaded model.

## Streaming event types

Streaming responses are Server-Sent Events. Default (unnamed) `data:` lines carry chat completion chunks in OpenAI format; the stream ends with `data: [DONE]`. Named events are used for the agentic timeline:

| Event | Body |
|---|---|
| (default `data:`) | Chat completion chunk in OpenAI format. Stream terminator is `data: [DONE]`. |
| `agentic_tool_call_progress` | Tool-loop progress. Includes `round`, `tool_name`, `phase` (`calling` or `complete`), and structured `data`. |
| `file_produced` | A `File` object emitted during the run. Each file is sent once. |

Tool-progress `data.tool_type` is `code_execution`, `web_search`, or `custom`. Code execution events can include `images_base64` and `video_frames_base64`.

## Files

hanzo returns typed file outputs from agentic runs as first-class objects, separate from the model transcript.

### Request schema

| Field | Type | Notes |
|---|---|---|
| `files[].name` | string | Filename. Required. |
| `files[].format` | string | Format hint (`png`, `csv`, `json`, ...). Inferred from the extension if omitted. |
| `files[].description` | string | Optional hint surfaced to the model. |

Example:

```json
{
  "model": "default",
  "messages": [
    {"role": "user", "content": "Plot sin(x) and save as plot.png."}
  ],
  "enable_code_execution": true,
  "files": [{"name": "plot.png", "format": "png"}]
}
```

### Response schema

The non-streaming response gains a top-level `files` array of `File` objects:

| Field | Type | Notes |
|---|---|---|
| `id` | string | Stable id, format `file_<run>_r<round>_<idx>`. |
| `name` | string | Filename as written. |
| `format` | string | Open-ended format string. |
| `mime_type` | string | Content-Type. |
| `bytes` | integer | Body size. |
| `created_at` | integer | Unix epoch seconds. |
| `source` | object | `{"tool", "round", "turn"}` attribution. |
| `text` | string | Full text body for text files. Absent if elided. |
| `preview` | string | Short UTF-8 preview for text files. |
| `data_base64` | string | Base64 body for binary files. Absent if elided. |
| `code`, `message` | strings | Present if the file failed to materialize. |

Each entry in `agentic_tool_calls` carries a `file_ids` array listing the files attributable to that round.

Example response:

```json
{
  "files": [
    {
      "id": "file_abc_r0_0",
      "name": "plot.png",
      "format": "png",
      "mime_type": "image/png",
      "bytes": 14823,
      "source": {"tool": "hanzo_execute_python", "round": 0, "turn": 0},
      "data_base64": "iVBORw0KGgo..."
    }
  ],
  "agentic_tool_calls": [
    {
      "round": 0,
      "name": "hanzo_execute_python",
      "file_ids": ["file_abc_r0_0"]
    }
  ]
}
```

### `file_produced` event

Streaming requests emit each file as soon as it is produced. The body is the same `File` JSON as the non-streaming `files[]` entry.

```text
event: file_produced
data: {"id":"file_abc_r0_0","name":"plot.png","format":"png","mime_type":"image/png","bytes":14823,"source":{"tool":"hanzo_execute_python","round":0,"turn":0},"data_base64":"iVBORw0KGgo..."}
```

### Size policy

Bodies up to 8 MB ship inline (`text` or `data_base64`). Above the cap, the body field is omitted and the client fetches the raw bytes via `GET /v1/files/{id}/content`. Inside the model's context, text files only ever see the first 1024 bytes as a preview; the model uses `read_file` to inspect more.

### Files API

OpenAI-compatible Files endpoints. Upload (`POST /v1/files`) is not implemented; files arrive via agentic tool calls.

| Method | Path | Returns |
|---|---|---|
| `GET` | `/v1/files` | `{object: "list", data: [<File metadata>]}` |
| `GET` | `/v1/files/{id}` | File metadata JSON |
| `GET` | `/v1/files/{id}/content` | Raw bytes (Content-Type, Content-Length, Content-Disposition) |
| `DELETE` | `/v1/files/{id}` | `{id, object: "file", deleted: bool}` |

File metadata shape:

```json
{
  "id": "file_abc_r0_0",
  "object": "file",
  "bytes": 14823,
  "created_at": 1735632000,
  "filename": "plot.png",
  "purpose": "agent_output",
  "format": "png",
  "mime_type": "image/png",
  "source": {"tool": "hanzo_execute_python", "round": 0, "turn": 0}
}
```

`/v1/files/{id}/content` response codes:

| Code | Meaning |
|---|---|
| 200 | Body returned. |
| 404 | Unknown or expired file id. |
| 410 | File body was elided. |
| 422 | The file is an error placeholder. |

## OpenAI compatibility

See the [OpenAI compatibility reference](/hanzo/reference/openai-compatibility/) for the supported and unsupported fields.
