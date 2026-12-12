# Three.js island

Visual benchmark, separate from `benchmark/` (decode tok/s). `run_all_benches.sh` does not run this.

Two models were given the same prompt: a tropical island with palms, isometric, hexagonal cells. Each land cell is six stacked slabs. The top slab is grass. The five below are soil.

| Side | Author | File |
|------|--------|------|
| Left | Astra 6.3 | `astra/index.html` |
| Right | Qwen 4 | `qwen/index.html` |

The index page is a header plus those two frames.

## Qwen 4 result

One generation, not repeated. Taken from that response's `usage` object, which matches the 16:00 hourly row in `~/.omlx/usage.sqlite3` (`requests=1`). Astra’s file is on disk and was not scored.

| | |
|---|---|
| Model | `Qwen4-35B-A3B-oQ4e-mtp` |
| Prompt / cached / completion | 317 / 0 / 3,025 |
| Prefill | 16.83 s (18.8 tok/s) |
| Decode | 91.4 s (**33.1 tok/s**) |
| Request | 108.22 s (28.0 tok/s, prefill included) |
| Finish | `stop` |
| Model load, reported separately | 23.78 s |

This is not a `benchmark/` session. Those runs are 200-token coding prompts in one thermal window.

## Prompt cache

oMLX caches a prompt prefix on its own. The client does not send a cache key. Full blocks are 2,048 tokens on this serve (`PagedCacheManager`, SSD under `~/.omlx/cache`). A later request that starts with the same full blocks skips that prefill and reports `usage.prompt_tokens_details.cached_tokens`.

This prompt is 317 tokens, short of one block, so `cached_tokens` stayed 0. The cache helps the next call that reuses a long shared prefix, not the first short one. Keeping the model loaded avoids the 23.78 s load; that is separate from the prefix cache.

Serve the folder so the Three.js import maps load:

```bash
python3 -m http.server 8765 --directory threejs-bench
```

Open `http://127.0.0.1:8765/`.
