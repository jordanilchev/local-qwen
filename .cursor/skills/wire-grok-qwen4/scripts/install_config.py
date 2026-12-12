#!/usr/bin/env python3
"""Install or refresh the Grok Build [model.qwen4] block. Does not change [models].default."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BEGIN = "# BEGIN wire-grok-qwen4"
END = "# END wire-grok-qwen4"

BLOCK = """# BEGIN wire-grok-qwen4
[model.qwen4]
model = "Qwen4-35B-A3B-oQ4e-mtp"
base_url = "http://127.0.0.1:8000/v1"
name = "[local] Qwen4 35B"
description = "Local oMLX Qwen4-35B-A3B oQ4e-mtp (thinking on)"
api_backend = "chat_completions"
api_key = "local"
context_window = 16384
max_completion_tokens = 4096
temperature = 0.0
vision = false
supports_reasoning_effort = true
# END wire-grok-qwen4
"""


def apply(text: str) -> str:
    if BEGIN in text or END in text:
        if BEGIN not in text or END not in text:
            raise SystemExit("config has a partial wire-grok-qwen4 marker")
        pre, rest = text.split(BEGIN, 1)
        _, post = rest.split(END, 1)
        pre = pre.rstrip("\n")
        post = post.lstrip("\n")
        parts = [p for p in (pre, BLOCK.rstrip("\n"), post) if p]
        return "\n\n".join(parts) + "\n"
    base = text.rstrip("\n")
    if not base:
        return BLOCK if BLOCK.endswith("\n") else BLOCK + "\n"
    return base + "\n\n" + BLOCK


def self_test() -> None:
    first = apply('[models]\ndefault = "default"\n')
    assert 'default = "default"' in first
    assert first.count(BEGIN) == 1
    assert 'model = "Qwen4-35B-A3B-oQ4e-mtp"' in first
    assert "max_completion_tokens = 4096" in first
    assert "supports_reasoning_effort = true" in first
    second = apply(first)
    assert second == first
    assert apply("").count("[model.qwen4]") == 1
    try:
        apply(BEGIN + "\n")
    except SystemExit:
        pass
    else:
        raise SystemExit("partial marker was accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("install_config self-test PASS")
        return 0
    if args.config is None:
        parser.error("--config is required unless --self-test")
    path: Path = args.config
    path.parent.mkdir(parents=True, exist_ok=True)
    current = path.read_text() if path.exists() else ""
    updated = apply(current)
    if updated != current:
        path.write_text(updated)
        print(f"updated {path}")
    else:
        print(f"unchanged {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
