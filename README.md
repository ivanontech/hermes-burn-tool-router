# Hermes Burn Tool Router

**A tiny Rust/Burn neural router for Hermes Agent control-path selection.**

This repo demonstrates a fast pre-LLM classifier for Hermes-style agents. Instead of spending a full frontier-model call to decide “which tool family does this message need?”, the router predicts the likely route locally in sub-millisecond time.

```text
user message
   │
   ▼
MD5 hash embedding (384 dim)
   │
   ▼
169K-param Burn model
   │
   ▼
Hermes route/category
   │
   ▼
focused tool context or control path
```

## Why this exists

Agent systems are increasingly bottlenecked by routing overhead, context bloat, and unnecessary model calls. A small local model can handle the cheap classification layer so the expensive LLM is reserved for actual reasoning.

This project is intentionally hackable:

- Rust/Burn inference binary;
- PyTorch training/export script;
- SafeTensors model artifact;
- parity vectors to verify Rust output against PyTorch;
- Hermes-specific route categories, including CLI/control commands.

## Categories

The model predicts 13 categories:

- `terminal`
- `file_ops`
- `web`
- `browser`
- `memory`
- `skills`
- `delegate`
- `media`
- `messaging`
- `cron`
- `hermes_cli`
- `todo`
- `home_assistant`

`hermes_cli` covers commands like:

- `hermes config`
- `hermes tools enable web`
- `hermes skills list`
- `hermes gateway restart`
- `hermes cron list`
- `/model`
- `/reasoning high`
- `/fast`
- `/commands`
- `/restart`
- `/platforms`

## Model

```text
MD5 hash embedding (384 dim)
→ Linear(384→256)
→ GELU
→ LayerNorm
→ Linear(256→256)
→ GELU
→ LayerNorm
→ Linear(256→13)
→ Softmax
```

Current metadata:

- Parameters: `168,717` (~169K)
- Validation accuracy: ~`99.3%` on synthetic Hermes routing patterns
- Rust/Burn parity: max local diff around `0.0000076`
- Batched throughput on Apple Metal: ~`0.59µs/item` at batch 1024 in local benchmark

## Build

```bash
git clone https://github.com/ivanontech/hermes-burn-tool-router.git
cd hermes-burn-tool-router
cargo build --release
```

## Predict

```bash
./target/release/hermes-burn-tool-router predict \
  "hermes tools enable web" \
  tool_router.safetensors
```

Expected category:

```json
"hermes_cli"
```

Another example:

```bash
./target/release/hermes-burn-tool-router predict \
  "run ls -la in the terminal" \
  tool_router.safetensors
```

Expected category:

```json
"terminal"
```

## Verify Burn/Rust parity against PyTorch test vectors

```bash
./target/release/hermes-burn-tool-router \
  tool_router.safetensors \
  test_vectors.safetensors
```

Important expected line:

```text
[VERIFY] ✅ Matches PyTorch
```

## Retrain

```bash
python3 train_tool_router.py
```

Retraining regenerates:

- `tool_router.safetensors`
- `test_vectors.safetensors`
- `tool_router_meta.json`

## Files

```text
src/main.rs                 Burn/Rust inference binary
train_tool_router.py        PyTorch training/export script
tool_router.safetensors     exported model weights
test_vectors.safetensors    parity vectors for Rust verification
tool_router_meta.json       categories and training metadata
Cargo.toml                  Rust dependencies
```

## Integration sketch

The router can sit in front of Hermes tool loading or prompt construction:

```text
message → router → route hint → reduced toolset/context → main LLM call
```

That pattern is useful when a gateway or CLI session receives many short requests where the route is obvious but still needs to be robust.

## Verification

```bash
cargo fmt --check
cargo check
cargo build --release
```

Then run the parity command above.

## Public safety

This release intentionally includes no API keys, `.env` files, local Hermes config, auth files, session logs, private datasets, wallet material, or build artifacts. The included model/data artifacts are public demo artifacts for the router.

## Related

- [`ivanontech/skunkworks`](https://github.com/ivanontech/skunkworks) — AI ops dashboard and Alpha Radar cockpit.
- [`ivanontech/hermes-agent-burn`](https://github.com/ivanontech/hermes-agent-burn) — Rust/Burn local inference + training for agent-side signals.

## License

MIT
