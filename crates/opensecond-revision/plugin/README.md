# `opensecond-revision` Plugin for Claude Code & Codex

Connect `opensecond-revision-mcp` to Claude Code or Codex so coding agents track mutable world beliefs, detect contradictions instead of overwriting silently, and receive Doyle TMS staleness alerts when prior assumptions shift.

## 1. Build the MCP Binary

From the `cognition` repository root:

```bash
cargo build --release -p opensecond-revision --features mcp
```

The binary is emitted at:

```text
target/release/opensecond-revision-mcp
```

## 2. Register in Claude Code

### Option A — CLI registration

```bash
claude mcp add --transport stdio opensecond-revision \
  --env OPENSECOND_REVISION_DB="$HOME/.opensecond-cognition/revision.db" \
  --env OPENSECOND_REVISION_SCOPE="default" \
  -- /path/to/cognition/target/release/opensecond-revision-mcp
```

### Option B — Project `.mcp.json`

```json
{
  "mcpServers": {
    "opensecond-revision": {
      "command": "/path/to/cognition/target/release/opensecond-revision-mcp",
      "args": ["--scope", "default"],
      "env": {
        "OPENSECOND_REVISION_DB": "${HOME}/.opensecond-cognition/revision.db"
      }
    }
  }
}
```

Copy [`SKILL.md`](SKILL.md) into `.claude/skills/opensecond-revision/SKILL.md` (or `~/.claude/skills/opensecond-revision/SKILL.md`) so Claude automatically applies the belief-revision discipline.

## 3. Register in Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.opensecond_revision]
command = "/path/to/cognition/target/release/opensecond-revision-mcp"
args = ["--db", "/home/<user>/.opensecond-cognition/revision.db", "--scope", "default"]
```

Optionally copy [`SKILL.md`](SKILL.md) into your Codex skills directory (`~/.codex/skills/opensecond-revision/SKILL.md`).

## 4. Configuration Flags & Environment Variables

| Option | Env Var | Default | Purpose |
| --- | --- | --- | --- |
| `--db <path>` | `OPENSECOND_REVISION_DB` | `~/.opensecond-cognition/revision.db` | SQLite file path (WAL mode, auto-migrated) |
| `--scope <id>` | `OPENSECOND_REVISION_SCOPE` | `default` | Default multi-tenant `ScopeId` when tool calls omit `scope` |

## 5. Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `revision_assert_claim` | Assert a bi-temporal claim (`functional` or `set_valued`) and run AGM revision + TMS cascade |
| `revision_retract_claim` | Explicitly retract a claim (`K ÷ φ`) and cascade invalidations |
| `revision_register_dependency` | Link downstream artifacts/tasks to justification claims or upstream dependents |
| `revision_resolve_conflict` | Adjudicate an open `ConflictRecord` in favor of a winning claim |
| `revision_query_beliefs` | Query `active`, `valid_time`, or full `bitemporal` (`valid_at` + `recorded_at`) state + open conflicts |
| `revision_stale_dependents` | Inspect stale dependents and persisted Outbox `InvalidationEvent`s |
