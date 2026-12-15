# `opensecond-wake` Plugin for Claude Code & Codex

Connect `opensecond-wake-mcp` to Claude Code or Codex so always-on agents gate incoming messages, emails, alerts, and timer polls through a 3-tier salience cascade, Value of Computation math, leaky integrate-and-fire coalescing, online `NO_REPLY` calibration, and durable leases.

## 1. Build the MCP Binary

From the `cognition` repository root:

```bash
cargo build --release -p opensecond-wake --features mcp
```

The binary is emitted at:

```text
target/release/opensecond-wake-mcp
```

## 2. Register in Claude Code

### Option A — CLI registration

```bash
claude mcp add --transport stdio opensecond-wake \
  --env OPENSECOND_WAKE_DB="$HOME/.opensecond-cognition/wake.db" \
  --env OPENSECOND_WAKE_SCOPE="default" \
  -- /path/to/cognition/target/release/opensecond-wake-mcp
```

### Option B — Project `.mcp.json`

```json
{
  "mcpServers": {
    "opensecond-wake": {
      "command": "/path/to/cognition/target/release/opensecond-wake-mcp",
      "args": ["--scope", "default"],
      "env": {
        "OPENSECOND_WAKE_DB": "${HOME}/.opensecond-cognition/wake.db"
      }
    }
  }
}
```

Copy [`SKILL.md`](SKILL.md) into `.claude/skills/opensecond-wake/SKILL.md` (or `~/.claude/skills/opensecond-wake/SKILL.md`) so Claude applies the attention-gating and lease-commit discipline automatically.

## 3. Register in Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.opensecond_wake]
command = "/path/to/cognition/target/release/opensecond-wake-mcp"
args = ["--db", "/home/<user>/.opensecond-cognition/wake.db", "--scope", "default"]
```

Optionally copy [`SKILL.md`](SKILL.md) into `~/.codex/skills/opensecond-wake/SKILL.md`.

## 4. Configuration Flags & Environment Variables

| Option | Env Var | Default | Purpose |
| --- | --- | --- | --- |
| `--db <path>` | `OPENSECOND_WAKE_DB` | `~/.opensecond-cognition/wake.db` | SQLite file path (WAL mode, auto-migrated) |
| `--scope <id>` | `OPENSECOND_WAKE_SCOPE` | `default` | Default multi-tenant `ScopeId` when tool calls omit `scope` |

## 5. Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `wake_ingest_signal` | Run Tier 0 / Tier 1 salience cascade, VoC gating, and bucket accumulation; mints a `WakeLease` if woken |
| `wake_poll_due` | Flush expired coalescing or quiet-hours deferral buckets into `WakeLease`s |
| `wake_claim_lease` | Exclusively claim a `Pending` lease with TTL fencing |
| `wake_commit_outcome` | Commit `acted`, `no_reply`, or `missed_urgency` and update online source calibration |
| `wake_reclaim_expired` | Return crashed/expired `Claimed` leases back to `Pending` with `idempotency_key` intact |
| `wake_source_stats` | Inspect Beta-Bernoulli calibration state, pending buckets, and leases for a scope |
