#!/usr/bin/env python3
"""Concurrency check for local Qwen4 oMLX (not a fair thermal session).

Fires the coding prompts at concurrency 1, 2, and 4 with thinking on or off.
Use after the fair `BENCH_FAMILY=qwen4` session when you want aggregate tok/s
under overlap. Decode still mostly queues on this chip with MTP.

Usage:
    BENCH_ENABLE_THINKING=1 .venv/bin/python -m benchmark.bench_omlx_parallel
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmark._lib import (
    CODING_PROMPTS,
    MAX_TOKENS,
    bench_omlx_chat,
    get_timestamp_iso8601,
    omlx_enable_thinking_requested,
)
from benchmark.models import QWEN4_FAMILY

CONCURRENCIES = (1, 2, 4)


def _run_one(prompt_name: str, prompt_text: str, enable_thinking: bool):
    t0 = time.perf_counter()
    metrics = bench_omlx_chat(
        QWEN4_FAMILY.omlx_model,
        prompt_text,
        max_tokens=MAX_TOKENS,
        base_url=QWEN4_FAMILY.omlx_base_url,
        enable_thinking=enable_thinking,
    )
    return {
        "prompt": prompt_name,
        "wall_s": time.perf_counter() - t0,
        "ttft_ms": metrics.ttft_ms,
        "decode_tps": metrics.decode_tps,
        "completion_tokens": metrics.completion_tokens,
        "cached_tokens": metrics.cached_tokens,
        "cpu_pct": metrics.cpu_pct,
    }


def wave(concurrency: int, enable_thinking: bool) -> dict:
    prompts = list(CODING_PROMPTS)
    # Repeat the set so concurrency 4 always has 4 jobs (3 unique + 1 repeat).
    while len(prompts) < concurrency:
        prompts.append(CODING_PROMPTS[len(prompts) % len(CODING_PROMPTS)])
    jobs = prompts[:concurrency]

    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(_run_one, name, text, enable_thinking) for name, text in jobs
        ]
        for fut in as_completed(futs):
            rows.append(fut.result())
    wall = time.perf_counter() - t0
    tokens = sum(r["completion_tokens"] for r in rows)
    return {
        "concurrency": concurrency,
        "wall_s": wall,
        "completion_tokens": tokens,
        "aggregate_tok_s": (tokens / wall) if wall > 0 else 0.0,
        "per_request": sorted(rows, key=lambda r: r["prompt"]),
    }


def main() -> None:
    enable_thinking = omlx_enable_thinking_requested()
    ts = get_timestamp_iso8601()
    print(
        f"omlx parallel · thinking={enable_thinking} · model={QWEN4_FAMILY.omlx_model}",
        flush=True,
    )
    # One warm request so cold load is not charged to concurrency 1.
    warm = CODING_PROMPTS[0]
    bench_omlx_chat(
        QWEN4_FAMILY.omlx_model,
        warm[1],
        max_tokens=32,
        base_url=QWEN4_FAMILY.omlx_base_url,
        enable_thinking=enable_thinking,
    )
    print("warmup done", flush=True)

    results = []
    for n in CONCURRENCIES:
        print(f"\n>>> concurrency={n}", flush=True)
        row = wave(n, enable_thinking)
        results.append(row)
        print(
            f"c={n} wall={row['wall_s']:.2f}s tokens={row['completion_tokens']} "
            f"agg={row['aggregate_tok_s']:.1f} tok/s",
            flush=True,
        )
        for r in row["per_request"]:
            print(
                f"  {r['prompt']}: decode={r['decode_tps']:.1f} ttft={r['ttft_ms']:.0f}ms "
                f"tok={r['completion_tokens']} cached={r['cached_tokens']} "
                f"wall={r['wall_s']:.2f}s",
                flush=True,
            )

    out = {
        "ts": ts,
        "kind": "omlx_parallel",
        "model": QWEN4_FAMILY.omlx_model,
        "enable_thinking": enable_thinking,
        "max_tokens": MAX_TOKENS,
        "results": results,
    }
    path = Path(__file__).parent / "results" / f"omlx_parallel_thinking-{int(enable_thinking)}_{ts}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {path}", flush=True)


if __name__ == "__main__":
    main()
