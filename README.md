# Hermes Burn Tool Router

A tiny Burn/Rust neural router for Hermes Agent that pre-classifies user messages before the expensive LLM step.

It routes a message into a Hermes tool/control category in sub-millisecond time, letting Hermes narrow tool context and choose faster, smarter paths.

## Why this exists

LLMs are good at reasoning, but using a full LLM call just to decide “which tool family does this message need?” is slow and wasteful. This project demonstrates a hackathon-friendly fast path:

```text
User message → MD5 hash embedding → 169K-param Burn model → route/category → focused Hermes path
```

## Categories

The model currently predicts 13 categories:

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

`hermes_cli` is the Hermes-specific control path. It covers examples like:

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

## Build

```bash
cargo build --release
```

## Predict

```bash
./target/release/hermes-burn-tool-router predict "hermes tools enable web" tool_router.safetensors
```

Expected category:

```json
"hermes_cli"
```

Another example:

```bash
./target/release/hermes-burn-tool-router predict "run ls -la in the terminal" tool_router.safetensors
```

Expected category:

```json
"terminal"
```

## Verify Burn/Rust parity against PyTorch test vectors

```bash
./target/release/hermes-burn-tool-router tool_router.safetensors test_vectors.safetensors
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

## Model

Architecture:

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
- Rust/Burn parity: max diff around `0.0000076` in local verification
- Batched throughput on Apple Metal: ~`0.59µs/item` at batch 1024 in local benchmark

## Files

- `src/main.rs` — Burn/Rust inference binary
- `train_tool_router.py` — PyTorch training/export script
- `tool_router.safetensors` — exported model weights
- `test_vectors.safetensors` — parity vectors for Rust verification
- `tool_router_meta.json` — categories and training metadata

## Security note

This public release intentionally includes no API keys, `.env` files, local Hermes config, auth files, session logs, or build artifacts. The model/data artifacts included here are intentionally public demo artifacts for the router.

## License

MIT
