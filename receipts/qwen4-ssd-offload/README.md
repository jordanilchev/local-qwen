# Qwen4 + SSD offload — receipts

Local `Qwen4-35B-A3B-oQ4e-mtp` on oMLX (M4 Air 32 GB). Two SSD paths matter:

1. **PLE SSD offload** (`qwen4_ple_ssd_offload`) — the ~20B n-gram table stays on disk. Serve footprint is about **21.3 GB** wired, so the model fits under a 24 GB memory guard instead of needing the full ~34 GB resident.
2. **Paged SSD prefix cache** — full **2048-token** blocks under `~/.omlx/cache`. Shared system prompts that clear one block skip most prefill on later requests.

Context window for this serve: **16384** (settled after a push eval). MTP on. Machine bandwidth **120 GB/s**.

## Context window push (2026-12-12)

Same quant, PLE SSD offload. Metal recommended working set ~25 GB caps the useful guard.

| Window | Probe | Prompt tokens | Cached | Wall | Footprint | Notes |
|-------:|-------|--------------:|-------:|-----:|----------:|-------|
| 8192 | repetitive fill | 7393 | 6144 | 5.7 s | 23 GB | OK |
| 16384 | repetitive fill | 14682 | 12288 | 10.6 s | 23 GB | OK — daily default |
| 32768 | repetitive fill | 29329 | 24576 | 18.4 s | 24 GB | OK capacity |
| 32768 | unique uncached | 25264 | 0 | 89 s | 24 GB | OK but TTFT 88 s, decode ~9.4 tok/s, soft memory pressure |

JSON: `ctx8192_fill7500.json`, `ctx16384_fill15000.json`, `ctx32768_fill30000.json`, `ctx32768_unique_ladder.json`. Probe helper: `scripts/eval_qwen4_context.py`.

## Coding session (thinking off)

Fair protocol: session `20261212T151335Z`, 200 tokens, greedy, 2 warmups + 5 timed runs.

| Prompt | tok/s p50 | TTFT p50 (ms) | TTFT p99 (ms) |
|--------|----------:|--------------:|--------------:|
| code-algo | 37.9 | 252 | 489 |
| code-async | 28.1 | 337 | 1134 |
| code-cache | 39.2 | 264 | 1058 |
| **Avg** | **35.1** | 284 | — |

CPU during decode ≈ **30% of one core** (~3% of 10 cores). JSON: `omlx_Qwen4-35B-A3B-oQ4e-mtp_20261212T151335Z.json`.

## Coding session (thinking on)

Same fair protocol: session `20261212T165408Z`, `BENCH_ENABLE_THINKING=1`.

| Prompt | tok/s p50 | TTFT p50 (ms) | TTFT p99 (ms) | CPU p50 (%) |
|--------|----------:|--------------:|--------------:|------------:|
| code-algo | 32.5 | 230 | 270 | 33 |
| code-async | 35.5 | 199 | 255 | 43 |
| code-cache | 34.5 | 218 | 247 | 44 |
| **Avg** | **34.2** | 216 | — | 40 |

Close to thinking-off under the fair cooldown protocol (unlike the non-fair parallel probe below). JSON: `omlx_Qwen4-35B-A3B-oQ4e-mtp_20261212T165408Z.json`.

## Shared-prefix concurrency (SSD cache)

Same model, thinking off, 128 max tokens. Shared system ≈ 2534 prompt tokens (≥ one cache block).

| Setup | Wall | Aggregate | Cache |
|-------|-----:|----------:|-------|
| 4 sequential, shared system | 9.6 s | 21 tok/s | ~2522 hit |
| 4 concurrent, shared system | 7.5 s | **27 tok/s** | ~2534 hit |
| 4 concurrent, unique systems | 32.2 s | 7 tok/s | 0 |
| 4 concurrent, no system | 11.4 s | 18 tok/s | 0 |

Decode still mostly queues. The win is prefill reuse from SSD, not multithread. JSON: `shared_prefix_concurrency_20261212.json`.

## Parallel coding prompts (thinking on)

Not a fair thermal session. Aggregate tok/s does not rise with concurrency.

| Concurrent | Wall | Aggregate |
|-----------:|-----:|----------:|
| 1 | 8.5 s | 23.4 tok/s |
| 2 | 17.5 s | 22.8 tok/s |
| 4 | 37.5 s | 21.3 tok/s |

JSON: `omlx_parallel_thinking-1_20261212T165258Z.json`.

## Reproduce

```bash
# Fair coding (thinking off)
BENCH_FAMILY=qwen4 .venv/bin/python -m benchmark.bench_session

# Fair coding (thinking on)
BENCH_FAMILY=qwen4 BENCH_ENABLE_THINKING=1 .venv/bin/python -m benchmark.bench_session

# Parallel probe
BENCH_ENABLE_THINKING=1 .venv/bin/python -m benchmark.bench_omlx_parallel
```

Serve: `omlx serve --model-dir ~/.omlx/models --host 127.0.0.1 --port 8000 --memory-guard-gb 24 --headless` with `qwen4_ple_ssd_offload` true in `~/.omlx/model_settings.json`.
