# `opensecond-route`

**Zero-I/O, clock-free, 5-stage generic routing and decision kernel**: Denning / DIFC `TrustLattice` with private-constructor `Admissible<A>` proof token, deterministic `RuleTable`, pluggable `SemanticScorer` / `CascadeScorer` ports with pure-Rust `CentroidScorer`, finite-sample `SplitConformalGate` abstention, and privacy-monotone `BanditCalibrator` with hysteresis rule promotion.

Companion visual explainer: **[opensecond.github.io/cognition/route/](https://opensecond.github.io/cognition/route/)**

---

## Input → What Happens → Output (Before Any Theory)

One `DecisionEngine` instance runs three unrelated routing domains purely by swapping the caller-defined action enum `A`, label clearances, and rules:

- **Input:**
  1. **Call Site 1 (Inbound Message Intake):** a private WhatsApp message (`PersonalPrivate`, `cloud_allowed: false`) carrying an `"urgent"` tag whose Stage 1 rule tries to force `WorkSlackEng`; a work Slack alert on `#eng-alerts`; an ambiguous vendor email from `billing@acme.example` followed by 3 identical owner corrections.
  2. **Call Site 2 (In-Channel Main Dispatch):** a quick follow-up with clear Stage 2a centroid margin, and an ambiguous multi-step request below the `0.25` margin threshold.
  3. **Call Site 3 (Compute Cascade):** the exact same hard concurrency-audit prompt (`difficulty = 0.94`) run under `Internal (cloud_allowed: true)` and `PersonalPrivate (cloud_allowed: false)` after pre-training the bandit heavily on `FrontierCloud`.

- **What Happens:**
  1. **Stage 0 (`TrustLattice`)** filters every candidate sink before any rule, scorer, or bandit executes, emitting an unforgeable `Admissible<A>` token. On the private WhatsApp message, cloud/work destinations are pruned and the urgent rule forcing `WorkSlackEng` is logged in `blocked_rules`. On the private audit prompt, `FastMidCloud` and `FrontierCloud` are pruned even with `difficulty = 0.94` and 20 positive bandit confirmations.
  2. **Stage 1 (`RuleTable`)** commits the Slack alert immediately (`scorer_ran=false`), and after 3 owner corrections promotes `sender:billing@acme.example` (Wilson lower CI `0.647`) into `Stage1RuleTable` only.
  3. **Stage 2 (`CascadeScorer`)** resolves the quick follow-up with `deep_calls=0`, escalating to Stage 2b only on the ambiguous request (`deep_calls=1`).
  4. **Stage 3 (`SplitConformalGate`)** commits only on safe singletons (`|C_alpha| == 1`). On the vendor email tie it abstains with both candidates; on the private audit prompt `LocalSlm` falls below the raw quality floor (`0.60`), abstaining safely to `Some(LocalSlm)`.

- **Exact Output:**
```text
--- Call Site 1: Inbound Message Intake ---
1a private WhatsApp  -> Routed { action: LocalPersonalVault, path: ConformalCommit } | pruned=2 | blocked_rules=["r-urgent-to-slack"] | admissible=2
1b work Slack alert  -> Routed { action: WorkSlackEng, path: DeterministicRule } | matched_rule=r-eng-alerts | scorer_ran=false
1c ambiguous vendor  -> Abstain { candidates: [QuarantineTriage, FinanceInbox], safe_fallback: Some(QuarantineTriage), reason: AmbiguousPredictionSet } | conformal_set=[QuarantineTriage, FinanceInbox]
1d rule promotion    -> pattern=sender:billing@acme.example target=FinanceInbox ci=0.647 stage=Stage1RuleTable
1d next vendor email -> Routed { action: FinanceInbox, path: DeterministicRule } | matched_rule=r-promoted-acme-billing

--- Call Site 2: In-Channel Main Dispatch (CascadeScorer) ---
2a quick follow-up   -> Routed { action: InlineReply, path: ConformalCommit } | escalated=false | deep_calls=0
2b complex request   -> Routed { action: DelegateSpecialist, path: ConformalCommit } | escalated=true | deep_calls=1 | scorer=slm:deep-stage2b

--- Call Site 3: Compute Cascade (Privacy Prunes Cloud Tiers) ---
3a internal audit    -> Routed { action: FrontierCloud, path: ConformalCommit } | pruned=0 | admissible=4
3b private audit     -> Abstain { candidates: [LocalSlm], safe_fallback: Some(LocalSlm), reason: BelowQualityFloor } | pruned=2 | admissible=2
```

Run it: `cargo run -p opensecond-route --example walkthrough`.

---

## Reading Map (Start Here)

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/lattice.rs`](src/lattice.rs) | `Secrecy`, `Integrity`, `TrustLabel`, `SinkClearance`, `DeclassificationGrant`, `may_flow`, private-constructor `Admissible<A>`, `TrustLattice` |
| 2 | [`src/rules.rs`](src/rules.rs) | `RoutingAttributes`, `AttributeMatcher`, `Rule`, `RuleAction`, priority-ordered `RuleTable` strictly within `&Admissible<A>` |
| 3 | [`src/scorer.rs`](src/scorer.rs) | `ScoreDistribution`, `SemanticScorer`, `l2_normalize`, `cosine_similarity`, `CentroidScorer`, `CascadeScorer` |
| 4 | [`src/conformal.rs`](src/conformal.rs) | `SplitConformalGate`, finite-sample quantile `q_hat`, `prediction_set`, `ConformalVerdict`, `AbstainReason` |
| 5 | [`src/calibrator.rs`](src/calibrator.rs) | `BetaPosterior`, `wilson_lower_bound`, `HysteresisConfig`, `BanditCalibrator`, `RulePromotionProposal` (`Stage1RuleTable` only) |
| 6 | [`src/engine.rs`](src/engine.rs) | `DecisionEngine`, `RouteRequest`, `RouteOutcome`, `DecisionTrace` |
| 7 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | The five formal pillars, the thalamic relay parallel, and where the model stops holding |
| 8 | [`docs/ADR-0001-route-architecture.md`](docs/ADR-0001-route-architecture.md) | Architectural decisions, security boundaries, and accepted trade-offs |
| 9 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | All three call sites above, end to end |

The crate has no Cargo features, zero I/O, zero ambient clock, and zero external ML crates — only `serde` and `thiserror` as dependencies.

---

## Quick Usage

```rust
use opensecond_route::{
    BanditCalibrator, Candidate, DecisionEngine, DecisionPath, Integrity, RouteOutcome,
    RouteRequest, RuleTable, Secrecy, SinkClearance, SplitConformalGate, TrustLabel,
    TrustLattice, UniformScorer,
};

let engine = DecisionEngine::new(
    TrustLattice::new(),
    RuleTable::new(),
    UniformScorer,
    SplitConformalGate::with_quantile(0.05, 0.35).unwrap(),
    BanditCalibrator::default(),
);

let label = TrustLabel::new(
    Secrecy::PersonalPrivate,
    Integrity::OwnerTrusted,
    ["owner"],
    false,
);

let trace = engine.decide(&RouteRequest {
    ctx: &(),
    label: &label,
    candidates: vec![
        Candidate {
            action: "local-vault",
            clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
        },
        Candidate {
            action: "cloud-slack",
            clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
        },
    ],
    safe_fallback: Some("local-vault"),
    context_key: None,
    now_ms: 0,
});

assert_eq!(
    trace.outcome,
    RouteOutcome::Routed {
        action: "local-vault",
        path: DecisionPath::ConformalCommit,
    }
);
```

## Adapting it to a host

- **Action enums & principals:** `DecisionEngine<Ctx, A, S, P>` is generic over any `A: Clone + Ord` and `P: Ord + Clone`.
- **Stage 0 authority:** hydrate `TrustLabel`, `SinkClearance`, and scoped `DeclassificationGrant`s from your authorization layer before calling `decide`.
- **Embeddings & SLMs:** compute vectors in your host runtime (e.g., `EmbeddingGemma-300M`, `BGE`, or a co-resident small language model) and feed them through `CentroidScorer` or a custom `SemanticScorer`.
- **Time:** pass `now_ms: i64` explicitly on every `RouteRequest` and `FeedbackEvent`.

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE).
