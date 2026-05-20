#!/usr/bin/env python3
"""Emit a Hermes toolset hint from the Burn router JSON output.

Usage:
  scripts/route_hint.py "search X for trending Base coins"

This is an integration shim, not a replacement for the main LLM. A future Hermes
hook can call this before prompt/tool-schema construction and use the returned
`enabled_toolsets` as a narrow first-pass hint when confidence is high.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "hermes-burn-tool-router"
MODEL = ROOT / "tool_router.safetensors"
META = ROOT / "tool_router_meta.json"


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: route_hint.py 'message text'", file=sys.stderr)
        return 2
    if not BIN.exists():
        print(f"missing binary: {BIN}; run `cargo build --release`", file=sys.stderr)
        return 2

    message = " ".join(sys.argv[1:])
    pred = json.loads(subprocess.check_output([str(BIN), "predict", message, str(MODEL)], text=True))
    meta = json.loads(META.read_text())
    category = pred["category"]
    confidence = float(pred["confidence"])
    toolsets = meta.get("toolsets_per_category", {}).get(category, [])

    # Conservative: only narrow toolsets when the tiny model is confident.
    # Otherwise let Hermes expose the normal platform tool surface.
    hint = {
        "message": message,
        "category": category,
        "confidence": confidence,
        "enabled_toolsets": toolsets if confidence >= 0.72 else [],
        "mode": "narrow" if confidence >= 0.72 else "fallback_full_surface",
        "raw": pred,
    }
    print(json.dumps(hint, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
