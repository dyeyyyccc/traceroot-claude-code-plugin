# traceroot-claude-code-plugin

Observability plugin for [Claude Code](https://docs.anthropic.com/en/docs/claude-code) that sends per-turn traces to [traceroot](https://traceroot.ai).

Each conversation turn becomes a trace in traceroot showing the LLM call, tool invocations, token usage, and any nested sub-agents — all grouped by session.

---

## Requirements

The hooks run through [`uv`](https://docs.astral.sh/uv/), which fetches Python 3.11+ and the traceroot SDK on demand. `uv` must be on your `PATH`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Without `uv` the plugin still installs, but the hooks fall back to your system `python3`, which normally lacks the SDK. They then exit quietly and no traces are sent.

---

## Installation

### Plugin marketplace (recommended)

```bash
claude plugin marketplace add traceroot-ai/traceroot-claude-code-plugin
claude plugin install traceroot-observability@traceroot-claude-code-plugin
```

Or, from within Claude Code using the `/plugin` command:

```
/plugin marketplace add traceroot-ai/traceroot-claude-code-plugin
```

### Manual installation

Clone the repo and register the hook directory with Claude Code:

```bash
git clone https://github.com/traceroot-ai/traceroot-claude-code-plugin.git ~/.claude/plugins/traceroot
# then add the hooks path to your Claude Code config
```

---

## Configuration

Set the following environment variables (or add them to your shell profile):

| Variable | Required | Description |
|---|---|---|
| `TRACEROOT_API_KEY` | Yes | Your traceroot API key. Find it at [app.traceroot.ai](https://app.traceroot.ai) → Settings → API Keys. |
| `TRACEROOT_HOST_URL` | No | traceroot ingest endpoint. Defaults to the hosted service. Set this only when self-hosting. |
| `TRACEROOT_PLUGIN_MAX_CHARS` | No | Longest prompt, reply, or tool input/output kept per span, in characters. Longer values keep their start and end and drop the middle. Default `20000`. |
| `TRACEROOT_PLUGIN_DEBUG` | No | Set to `true` to write hook diagnostics to a log file (see [Troubleshooting](#troubleshooting)). Default off. |

Example (add to `~/.zshrc` or `~/.bashrc`):

```bash
export TRACEROOT_API_KEY="tr-..."
# Optional: only needed for self-hosted deployments
# export TRACEROOT_HOST_URL="https://your-traceroot.example.com"
```

Restart Claude Code (or open a new terminal session) after setting the variables.

---

## Troubleshooting

If no traces show up in traceroot:

1. Check that `uv --version` works in the shell you start Claude Code from.
2. Check that `TRACEROOT_API_KEY` is set. Without it no traces are sent.
3. Turn on debug logging:

   ```bash
   export TRACEROOT_PLUGIN_DEBUG=true
   ```

   Then restart Claude Code from that shell and run a turn. A variable exported after Claude Code started does not reach the hooks.

   The hooks never block Claude Code, so errors are not shown there. With debug on, `~/.claude/state/traceroot/debug.log` records each hook run, what it found in the transcript, and any error raised before the traces are sent, such as a missing SDK. A failure while sending (network down, rejected API key) is not written to this log.
