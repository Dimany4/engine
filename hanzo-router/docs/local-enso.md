# Local Enso for Gen

Set `HANZO_ENSO_DECISION_MODEL=rules` before starting the local server.
Load Zen weights separately under the names `zen7`, `zen7-coder`, or both.
Point Gen at that local server's chat completions endpoint and choose
`enso` as the model. Verify it appears in `GET /v1/models`.

With both models available, rules inspect up to 4096 characters of the last
user message. The selected model receives the normal chat context. The
selector keeps no prompt log. With one model available, chat goes directly
to it. With neither available, the virtual route returns 503. No cloud
fallback is part of this route. Existing model names take precedence.
Leave the variable unset to disable the virtual route.

For optional in-process decisions, set the variable to a registered local
decision model ID instead of `rules`. This requires the kai feature, a
trusted runtime configured with a loopback Zen endpoint on 127.0.0.1 and a
backbone named `zen7` or `zen7-coder`. When both generators are loaded, a
missing decision model or invalid decision fails closed. A custom embedded
classifier can also use `PreparedEnso::route_with` directly.

The index stores registry references. It loads no weights and creates no
KV cache. Normal engine policies for project isolation, adapters and prefix
reuse still apply. The chat alias doesn't change server logging, client
telemetry, tool permissions or other endpoints.
