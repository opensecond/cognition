# `opensecond-focus` Plugin for Claude Code & Codex

Connect `opensecond-focus-mcp` to Claude Code or Codex so agents track interrupted goals on a Grosz & Sidner focus stack, avoid thrashing and tangent pollution via Sticky-CRP 3-way routing, honor dual Dominance/Precedence blockers, and pack bounded working memory via 4-tier MCKP.

## 1. Build the MCP Binary

From the `cognition` repository root:

```bash
cargo build --release -p opensecond-focus --features mcp
```

The binary is emitted at:

```text
target/release/opensecond-focus-mcp
```

## 2. Register in Claude Code

### Option A — CLI registration

```bash
claude mcp add --transport stdio opensecond-focus \
  --env OPENSECOND_FOCUS_DB="$HOME/.opensecond-cognition/focus.db" \
  --env OPENSECOND_FOCUS_SCOPE="default" \
  -- /path/to/cognition/target/release/opensecond-focus-mcp
```

### Option B — Project `.mcp.json`

```json
{
  "mcpServers": {
    "opensecond-focus": {
      "command": "/path/to/cognition/target/release/opensecond-focus-mcp",
      "args": ["--scope", "default"],
      "env": {
        "OPENSECOND_FOCUS_DB": "${HOME}/.opensecond-cognition/focus.db"
      }
    }
  }
}
```

Copy [`SKILL.md`](SKILL.md) into `.claude/skills/opensecond-focus/SKILL.md` (or `~/.claude/skills/opensecond-focus/SKILL.md`).

## 3. Register in Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.opensecond_focus]
command = "/path/to/cognition/target/release/opensecond-focus-mcp"
args = ["--db", "/home/<user>/.opensecond-cognition/focus.db", "--scope", "default"]
```

Optionally copy [`SKILL.md`](SKILL.md) into `~/.codex/skills/opensecond-focus/SKILL.md`.

## 4. Configuration Flags & Environment Variables

| Option | Env Var | Default | Purpose |
| --- | --- | --- | --- |
| `--db <path>` | `OPENSECOND_FOCUS_DB` | `~/.opensecond-cognition/focus.db` | SQLite file path (WAL mode, auto-migrated) |
| `--scope <id>` | `OPENSECOND_FOCUS_SCOPE` | `default` | Default multi-tenant `ScopeId` when tool calls omit `scope` |

## 5. Exposed MCP Tools

| Tool | Purpose |
| --- | --- |
| `focus_create_frame` | Register a new `FocusFrame` and optionally push it onto the discourse focus stack |
| `focus_route_turn` | Route an incoming turn via Sticky-CRP 3-way gate (lexical, embedding, or classifier mode) |
| `focus_transition` | Push, pop, suspend, resume, complete, archive frames or promote/dismiss candidate threads |
| `focus_update_dag` | Add/update steps and insert cycle-checked `Precedence` or `Dominance` edges |
| `focus_pack_context` | Run floor-constrained 4-tier MCKP context packing under `budget_tokens` |
| `focus_inspect` | Inspect stack, frames, steps, DAG edges, readiness, weighted rollup, ACT-R activations, and candidates |
