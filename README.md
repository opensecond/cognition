# OpenSecond Cognition

> The cognition layer of [OpenSecond](https://github.com/opensecond/opensecond): memory, grounding, belief revision, attention and perception, laid stone upon stone so each course braces the next.

**OpenSecond Cognition** is a public multi-crate Rust research workspace of standalone, composable building blocks. Each crate is written for two readers:

1. **A human studying the subject from first principles** — clean, linear modules with inline mathematical derivations, cognitive-science or algorithmic citations, architectural decision records, and runnable simulations.
2. **A systems engineer embedding a module cleanly** — zero-framework domain cores, hexagonal storage and model ports, multi-tenant scope isolation, strict lints (`unsafe_code = "deny"`, `missing_docs = "warn"`), and zero hidden I/O.

Read the visual explainers and mathematical walkthroughs on the OpenSecond explainer site: **[opensecond.github.io/cognition/](https://opensecond.github.io/cognition/)**

## Modules

Each crate ships a zero-I/O core by default; most add optional `sqlite` and `mcp` Cargo features.

| Crate | Status | Focus | Explainer |
| --- | --- | --- | --- |
| [`opensecond-mnemonic`](crates/opensecond-mnemonic) | **Live** | Human concept memory & active recall (FSRS-5 DSR + Zettelkasten graph + optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/mnemonic/](https://opensecond.github.io/cognition/mnemonic/) |
| [`opensecond-ground`](crates/opensecond-ground) | **Live** | Entity, relation, predicate (`EDC`), and UTC temporal grounding: Stage 0 `ExternalKey`, dual graphs, 3-way Bayes gate, and reversible clustering (+ optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/ground/](https://opensecond.github.io/cognition/ground/) |
| [`opensecond-revision`](crates/opensecond-revision) | **Live** | Bi-temporal AGM belief revision, epistemic entrenchment, conflict handling, and Doyle TMS cascades (+ optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/revision/](https://opensecond.github.io/cognition/revision/) |
| [`opensecond-compact`](crates/opensecond-compact) | **Live** | Zero-I/O observation masking, epistemic pruning, IB knapsack selection, 4-layer KV-cache stratification, and lossless MemGPT disk paging (+ optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/compact/](https://opensecond.github.io/cognition/compact/) |
| [`opensecond-wake`](crates/opensecond-wake) | **Live** | 3-tier salience cascade, Value of Computation gating, leaky integrate-and-fire coalescing, online `NO_REPLY` calibration, and durable leases (+ optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/wake/](https://opensecond.github.io/cognition/wake/) |
| [`opensecond-focus`](crates/opensecond-focus) | **Live** | Discourse focus stack (Grosz & Sidner), Sticky-CRP 3-way routing + candidate promotion, `ACT-R` activation, dual `Precedence`/`Dominance` DAGs, and 4-tier `MCKP` context packing (+ optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/focus/](https://opensecond.github.io/cognition/focus/) |
| [`opensecond-perceive`](crates/opensecond-perceive) | **Live** | Sans-I/O bilingual perception: constrained `GBNF` grammar export, verbatim UTF-8 byte-span checks, decision-token logprob calibration, strict Track A mutation gating, and typed 4-way fan-out (+ optional `sqlite` & `mcp` server) | [opensecond.github.io/cognition/perceive/](https://opensecond.github.io/cognition/perceive/) |
| [`opensecond-route`](crates/opensecond-route) | **Live** | Zero-I/O, clock-free 5-stage generic routing kernel: DIFC `TrustLattice` with compile-time `Admissible<A>` proof token, deterministic `RuleTable`, pluggable `SemanticScorer`/`CascadeScorer` + pure-Rust `CentroidScorer`, split-conformal abstention, and privacy-monotone online calibration (zero-I/O core only) | [opensecond.github.io/cognition/route/](https://opensecond.github.io/cognition/route/) |
| [`opensecond-scope`](crates/opensecond-scope) | **Live** | Space-rooted conversation Scope tree: flat ongoing Channels, bounded Threads and Tasks, Scope Cards (`<= 1,500` chars), typed `depends_on` / `informs` / `relates_to` links, structural read rules, roll-up targets, and budgeted boot context packing (zero-I/O core only) | [opensecond.github.io/cognition/scope/](https://opensecond.github.io/cognition/scope/) |
| `opensecond-provenance` | Planned | Claim lineage, excerpt grounding, and verifiable citation graphs | — |

## Human Reading Guide

Every live crate in this workspace follows the same reading path:

1. **`crates/<name>/README.md`** — scope, module map, and minimal usage snippet.
2. **`crates/<name>/docs/CONCEPTS.md`** — the underlying science, terminology, and where the models stop holding.
3. **`crates/<name>/docs/ADR-*.md`** — why the crate is shaped the way it is and which trade-offs were accepted.
4. **`crates/<name>/src/lib.rs`** — the crate-level tour telling you the exact file order to read from primitives up to the façade.
5. **`crates/<name>/examples/`** — runnable simulations you can trace line by line.

## Quickstart

```bash
# Run pure-core tests (default features)
cargo test --workspace

# Run full test suite including SQLite persistence parity and MCP stdio server
cargo test --workspace --all-features

# Run the 30-day learning simulation for opensecond-mnemonic
cargo run -p opensecond-mnemonic --example walkthrough

# Run the multi-day entity, predicate (EDC), and UTC temporal grounding simulation for opensecond-ground
cargo run -p opensecond-ground --example walkthrough

# Run the software-release belief revision simulation for opensecond-revision
cargo run -p opensecond-revision --example walkthrough

# Run the 40-turn provider-reversal context compaction simulation for opensecond-compact
cargo run -p opensecond-compact --example walkthrough

# Run the 24-hour salience cascade and VoC simulation for opensecond-wake
cargo run -p opensecond-wake --example walkthrough

# Run the multi-topic interleaving, DAG rollup, and MCKP packing walkthrough for opensecond-focus
cargo run -p opensecond-focus --example walkthrough

# Run the bilingual constrained-GBNF, mutation-gating, and decision-token calibration walkthrough for opensecond-perceive
cargo run -p opensecond-perceive --example walkthrough

# Run the 3-call-site DIFC trust lattice, cascade scorer, conformal abstention, and bandit calibration walkthrough for opensecond-route
cargo run -p opensecond-route --example walkthrough

# Run the Space-rooted Scope tree, typed links, roll-up, and boot context walkthrough for opensecond-scope
cargo run -p opensecond-scope --example walkthrough

# Build local API documentation with zero missing-docs warnings
cargo doc --workspace --all-features --no-deps --open
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), copyright `aboudzein`.
