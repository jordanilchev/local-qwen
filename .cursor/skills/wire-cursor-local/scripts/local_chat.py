#!/usr/bin/env python3
"""Local OpenAI-compatible chat CLI (same Mac as the server — use localhost).

Cursor `agent` cannot use Override OpenAI Base URL; this is the CLI path for
local Qwen / any OpenAI-compatible server.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any


def chat(
    base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str,
    max_tokens: int,
    stream: bool,
) -> str:
    url = f"{base.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    if not stream:
        with urllib.request.urlopen(req, timeout=600) as resp:
            payload = json.loads(resp.read().decode())
        return payload["choices"][0]["message"]["content"] or ""

    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                parts.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
    sys.stdout.write("\n")
    return "".join(parts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8007/v1"),
    )
    p.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "qwen3.8-27b-dflash2"),
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "local"),
    )
    p.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_TOKENS", "1024")))
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("prompt", nargs="*", help="One-shot prompt; omit for REPL")
    args = p.parse_args()

    # Quick health
    try:
        health_base = args.base.rsplit("/v1", 1)[0]
        urllib.request.urlopen(f"{health_base}/health", timeout=3)
    except Exception as exc:  # noqa: BLE001
        print(
            f"server not reachable at {args.base} ({exc}). "
            "Start dflash2_server or pass --base.",
            file=sys.stderr,
        )
        return 1

    messages: list[dict[str, str]] = []
    stream = not args.no_stream

    if args.prompt:
        messages.append({"role": "user", "content": " ".join(args.prompt)})
        try:
            if stream:
                chat(
                    args.base,
                    args.model,
                    messages,
                    api_key=args.api_key,
                    max_tokens=args.max_tokens,
                    stream=True,
                )
            else:
                print(
                    chat(
                        args.base,
                        args.model,
                        messages,
                        api_key=args.api_key,
                        max_tokens=args.max_tokens,
                        stream=False,
                    )
                )
        except urllib.error.HTTPError as exc:
            print(exc.read().decode(errors="replace"), file=sys.stderr)
            return 1
        return 0

    print(f"local-qwen  model={args.model}  base={args.base}")
    print("Type a message. /exit to quit. /clear to reset history.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in {"/exit", "/quit"}:
            return 0
        if line == "/clear":
            messages.clear()
            print("(cleared)")
            continue
        messages.append({"role": "user", "content": line})
        try:
            sys.stdout.write("qwen> ")
            sys.stdout.flush()
            text = chat(
                args.base,
                args.model,
                messages,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
                stream=stream,
            )
            if not stream:
                print(text)
            messages.append({"role": "assistant", "content": text})
        except urllib.error.HTTPError as exc:
            print(exc.read().decode(errors="replace"), file=sys.stderr)
            messages.pop()
        except Exception as exc:  # noqa: BLE001
            print(f"error: {exc}", file=sys.stderr)
            messages.pop()


if __name__ == "__main__":
    raise SystemExit(main())
