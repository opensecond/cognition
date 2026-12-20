# ADR-0001: Architecture of `opensecond-route`

- **Status:** Accepted
- **Date:** 2026-12-20
- **Context:** Designing a reusable, zero-I/O Rust routing and decision kernel for `opensecond/cognition` (`crates/opensecond-route`) capable of serving inbound message intake, in-channel dispatch, compute tier selection, and standalone external Cargo applications without duplicating privacy, rule, scoring, or calibration logic.

---

## Decisions

### 1. Single layered generic crate instead of a monolith or premature split
Putting OpenSecond Spaces, Slack envelopes, or provider quota tables inside the router would create a non-reusable god-object that mixes security policy with ML heuristics. Conversely, splitting Stage 0 into a separate crate immediately would allow callers to invoke routing without calling the gate first unless tightly coupled across crates.

A single crate generic over `<Ctx, A, S, P>` isolates Stages 0–4 as clean internal modules while exposing zero domain concepts. If a second Cognition crate (such as compaction or memory retrieval) later requires general taint-tracked flow control, `src/lattice.rs` can be extracted cleanly into `opensecond-ifc` with a re-export and zero breaking API change.

### 2. Private-constructor `Admissible<A>` without `Deserialize`
`Admissible<A>` has strictly private fields and deliberately omits `Deserialize`. Only `TrustLattice::admit` constructs a fresh proof token, and `Admissible::retain_subset` can strictly shrink it. Stages 1–3 take `&Admissible<A>`, converting accidental privacy bypasses into compile-time errors. As defense-in-depth, `engine.rs` also strips any out-of-set action returned by a buggy custom `SemanticScorer`.

### 3. Log-probability shifting instead of mutating raw scores
Stage 1 `Boost` deltas and Stage 4 `BanditCalibrator` log-odds shifts are applied in log-probability space (`ln(p.max(1e-12)) + shift`) and re-softmaxed while preserving each action's original `raw_score`. When all shifts are zero, the scorer's exact calibrated distribution passes through unchanged, keeping Stage 3's conformal calibration and raw-score quality floor honest.

### 4. `PromotionTarget` restricted to `Stage1RuleTable`
Online rule promotion emits proposals carrying a single-variant enum `PromotionTarget::Stage1RuleTable`. Even after repeated identical user corrections, online learning cannot propose or apply modifications to Stage 0 `TrustLattice`.

### 5. Pure core: zero I/O, zero ambient clock, zero ML dependencies
Only `serde` and `thiserror` are linked. All timestamps (`now_ms: i64`) are passed explicitly on `RouteRequest`, `DeclassificationGrant`, and `FeedbackEvent`. Host applications own embedding models, small language models, authorization tuple lookups, and persistence.

### 6. Agent routing and the three-tier ladder as additive modules
Agent routing (`agent.rs`) and the adaptive ladder (`cascade.rs`) sit beside `DecisionEngine` rather than inside it, and reuse Stage 0, Stage 1 and Stage 3 unchanged. The Space wall is enforced before Stage 0 (`AgentRoster::in_space` never turns another Space's agent into a candidate), and a directly addressed agent is either routed through the private-constructor `AgentTarget` or refused, never silently rerouted. Model tiers reach models only through synchronous `QueryEncoder` / `TieBreaker` ports, so the crate stays zero-I/O. The tie-breaker runs only on an ambiguous multi-element conformal set, keeping its cost to the genuinely hard tail.

### 7. Cloud triage needs a ticket no local-only label can mint
`LowResourceFallback::CloudFastTriage` carries a `CloudTriageTicket` with private fields and no `Deserialize`. Its only constructor refuses any label where `TrustLabel::is_local_only()` holds (`cloud_allowed == false` or `PersonalPrivate`) and checks the strict lattice without declassification grants, so even a host that mislabels personal data as cloud-allowed, or holds a broad grant, cannot push a local-only request to cloud triage. The honest local-only answers are a paired-device handoff or `FailClosedAskOnce`, whose answer becomes a deterministic Stage 1 rule scoped to its Space and `TrustScope`.

---

## Accepted Trade-Offs

- **Generic type parameters:** callers define their own action enum `A` and context `Ctx` (mitigated by sensible defaults for `S` and `P`, plus three runnable call-site examples in `examples/walkthrough.rs`).
- **Beta-Bernoulli bandit instead of full LinUCB matrix inversion:** avoids linear-algebra crate dependencies while supporting contextual preferences via `context_key` and keeping updates deterministic and human-inspectable.
- **No built-in `sqlite` or `mcp` feature:** avoids adding heavy optional dependencies before a concrete persistence schema is needed; `DecisionTrace`, `TrustLattice`, `SplitConformalGate`, and `BanditCalibrator` all derive `Serialize` / `Deserialize` so hosts persist them directly.
- **Fail-safe single-choice output:** `DecisionEngine` commits only on singleton `|C_alpha| == 1` and leaves multi-destination fan-out or owner clarification flows to the host.
- **Cascade fallback order is fixed:** a usable paired device is preferred over cloud triage even for cloud-allowed requests, keeping data on owner hardware at the cost of some latency.
