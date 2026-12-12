#!/usr/bin/env python3
"""Probe oMLX Qwen4 at a target context: fill prompt near the window, measure wall/TTFT/footprint."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "Qwen4-35B-A3B-oQ4e-mtp"
BASE = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.environ.get("OMLX_API_KEY", "local")


def omlx_pid() -> int | None:
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", "-iTCP:8000", "-sTCP:LISTEN", "-t"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        return None
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            return int(line)
    return None


def footprint_gb(pid: int | None) -> float | None:
    if pid is None:
        return None
    try:
        out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    for line in out.splitlines():
        if "Footprint:" in line:
            # e.g. Footprint: 22 GB
            parts = line.split("Footprint:")[-1].strip().split()
            if len(parts) >= 2 and parts[1].upper().startswith("GB"):
                return float(parts[0])
            if len(parts) >= 2 and parts[1].upper().startswith("MB"):
                return float(parts[0]) / 1024.0
    return None


def models_max_len() -> int | None:
    req = urllib.request.Request(
        f"{BASE}/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    for row in data.get("data") or []:
        if row.get("id") == MODEL:
            return int(row.get("max_model_len") or 0) or None
    return None


def chat(prompt: str, max_tokens: int = 64) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=raw,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            data = json.loads(resp.read())
        wall = time.perf_counter() - t0
        usage = data.get("usage") or {}
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return {
            "ok": True,
            "wall_s": wall,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "content_preview": content[:80].replace("\n", " "),
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        return {
            "ok": False,
            "wall_s": time.perf_counter() - t0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "content_preview": None,
            "error": f"HTTP {exc.code}: {detail}",
        }
    except Exception as exc:  # noqa: BLE001 — probe surface
        return {
            "ok": False,
            "wall_s": time.perf_counter() - t0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "content_preview": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def fill_prompt(target_tokens: int) -> str:
    """Grow a repetitive prompt until usage reports near target_tokens (probe once, scale)."""
    unit = (
        "Context fill block for local Qwen4 window evaluation. "
        "Keep counting quietly; do not summarize until asked. "
        "alpha bravo charlie delta echo foxtrot golf hotel india juliet. "
    )
    # First estimate tokens ≈ chars/4
    approx = max(1, target_tokens)
    text = (unit * ((approx * 4) // len(unit) + 1))[: approx * 4]
    probe = chat(text + "\n\nReply with OK only.", max_tokens=8)
    if not probe["ok"] or not probe["prompt_tokens"]:
        return text + "\n\nReply with OK only."
    got = int(probe["prompt_tokens"])
    # scale excluding the short instruction ~10 tokens
    if got < target_tokens:
        need = target_tokens - got
        text = text + (unit * ((need * 4) // len(unit) + 2))
    elif got > target_tokens + 64:
        keep = max(1, int(len(text) * target_tokens / got))
        text = text[:keep]
    return text + "\n\nReply with OK only. Do not repeat the filler."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill-tokens", type=int, required=True, help="Target prompt size to attempt")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pid = omlx_pid()
    row = {
        "ts": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
        "model": MODEL,
        "max_model_len": models_max_len(),
        "fill_tokens_target": args.fill_tokens,
        "footprint_gb_before": footprint_gb(pid),
        "pid": pid,
    }
    print(json.dumps({"phase": "before", **{k: row[k] for k in ("max_model_len", "footprint_gb_before", "pid")}}), flush=True)

    prompt = fill_prompt(args.fill_tokens)
    # fill_prompt already did one probe chat; measure the real filled call
    result = chat(prompt, max_tokens=args.max_tokens)
    pid2 = omlx_pid()
    row.update(result)
    row["footprint_gb_after"] = footprint_gb(pid2)
    row["max_model_len_after"] = models_max_len()

    print(json.dumps(row, indent=2), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(row, indent=2) + "\n")
    return 0 if row.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
