#!/usr/bin/env bash
set -euo pipefail
export CARGO_NET_GIT_FETCH_WITH_CLI=true GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0
cargo test --locked -p hanzo-engine -p hanzo-server-core -p hanzo-train -p hanzo-bench \
  --lib --bin coupled --bin track5_learning_perf -- --test-threads=1 \
  neural_edit_dsl domain_variant_composes extract_in_process_tier2_examples \
  responses_request_parses adaptive_inference:: hindsight:: zen7_telemetry:: \
  decode_graph_rows stale_graph_pins mixed_stack_rows deltastack_additive \
  personalized_revision_change personalized_graph_bindings explicit_delta_stack \
  coupled::tests gates::tests dispatch_proof_rejects custom_shapes_need
