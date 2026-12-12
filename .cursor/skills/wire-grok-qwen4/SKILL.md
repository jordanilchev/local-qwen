---
name: wire-grok-qwen4
description: >-
  Registers local Qwen4 (oMLX on 127.0.0.1:8000, model
  Qwen4-35B-A3B-oQ4e-mtp) as Grok Build model qwen4 and validates it.
  Use when the user says use local Qwen4, wire Qwen4, /model qwen4, or
  connect Qwen4 to Cursor or Grok Build. Grok Build calls localhost
  directly. Do not open a Cloudflare tunnel for this model.
---

# Wire Grok Build → local Qwen4

Grok Build is the product. It reads `~/.grok/config.toml` and can call `http://127.0.0.1:8000/v1` itself. Do not print Cursor Settings → Models values and do not start cloudflared for Qwen4.

## Do this

```bash
./.cursor/skills/wire-grok-qwen4/scripts/up.sh
```

`up.sh` writes the `[model.qwen4]` block if needed, starts oMLX when port 8000 is down, then runs `validate.py` with `--completion-cap 200`.

oMLX `enable_thinking` is on for this model. `max_tokens` is 4096 and `max_context_window` is 16384 in `~/.omlx/model_settings.json`. The Grok entry sets `max_completion_tokens` 4096, `context_window` 16384, and `supports_reasoning_effort = true`.

## After it passes

Tell the user:

- `/model qwen4` in the session, or `grok -m qwen4`
- The catalog id sent to oMLX is `Qwen4-35B-A3B-oQ4e-mtp`
- `[models].default` was not changed
- Localhost chat without a session: `./.cursor/skills/wire-grok-qwen4/scripts/cli.sh "Reply with OK only."`

## If it fails

- HTTP 409 from oMLX: the process cached an xgrammar import error. Restart oMLX (SIGTERM, then run `up.sh` again).
- Nothing on port 8000 after the wait: read `/tmp/wire-grok-qwen4-server.log`.
- A completion request above 256 tokens: leave the Grok cap at 256, or raise `max_tokens` in `~/.omlx/model_settings.json` and restart oMLX before raising `max_completion_tokens`.
