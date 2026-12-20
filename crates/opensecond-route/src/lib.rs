//! # `opensecond-route`
//!
//! **Zero-I/O, clock-free, 5-stage generic routing and decision kernel** written in pure Rust.
//!
//! Every routing problem in an assistant or service shares one mathematical skeleton: given an
//! event carrying a security label, deterministic overrides, competing candidate destinations, and
//! a risk budget, pick one permitted destination or fail safe. What differs between inbound
//! message intake, in-channel dispatch, and compute tiering is only the caller-defined action
//! enum `A`, label clearances, and rules.
//!
//! 1. **Stage 0 — [`lattice`] (`src/lattice.rs`):** Denning / DIFC trust lattice minting the
//!    private-constructor [`Admissible<A>`] proof token. Destinations that violate cloud egress,
//!    secrecy, integrity, or audience containment are pruned before any rule, scorer, or bandit
//!    executes.
//! 2. **Stage 1 — [`rules`] (`src/rules.rs`):** Priority-ordered deterministic [`RuleTable`]
//!    evaluated strictly inside `&Admissible<A>`.
//! 3. **Stage 2 — [`scorer`] (`src/scorer.rs`):** Pluggable [`SemanticScorer`] port, pure-Rust
//!    [`CentroidScorer`] (cosine similarity + margin, zero external ML crates), and
//!    [`CascadeScorer`] (cheap Stage 2a escalating to Stage 2b only below margin threshold).
//! 4. **Stage 3 — [`conformal`] (`src/conformal.rs`):** Finite-sample [`SplitConformalGate`]
//!    committing only on safe singleton prediction sets (`|C_alpha| == 1`) and failing safe with
//!    [`RouteOutcome::Abstain`] otherwise.
//! 5. **Stage 4 — [`calibrator`] (`src/calibrator.rs`):** Privacy-monotone Beta-Bernoulli
//!    [`BanditCalibrator`] with Schmitt-trigger hysteresis proposals targeting Stage 1 only.
//! 6. **Orchestrator — [`engine`] (`src/engine.rs`):** [`DecisionEngine`] returning a full
//!    auditable [`DecisionTrace<A>`] for every call.
//! 7. **Agent routing — [`agent`] (`src/agent.rs`):** Space-scoped [`AgentProfile`]s in an
//!    [`AgentRoster`], the private-constructor [`AgentTarget`] proof for directly addressed
//!    agents, and [`AskOncePrompt`] / [`LearnedBinding`] turning a user's once-only pick into a
//!    deterministic Stage 1 rule.
//! 8. **Adaptive ladder — [`cascade`] (`src/cascade.rs`):** [`CascadedScorer`] running Tier 0
//!    [`MicroCpuEmbed`], Tier 1 [`LocalNeuralCascade`] (tie-breaker only on ambiguous conformal
//!    sets) under a [`HardwareBudget`], then the Tier 2 [`LowResourceFallback`] whose
//!    `CloudFastTriage` arm needs a [`CloudTriageTicket`] that no local-only label can mint.
//!
//! The crate performs zero I/O, reads no clock (`now_ms` is always an argument), and depends only
//! on `serde` and `thiserror`.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use opensecond_route::{
//!     BanditCalibrator, Candidate, DecisionEngine, DecisionPath, Integrity, RouteOutcome,
//!     RouteRequest, RuleTable, Secrecy, SinkClearance, SplitConformalGate, TrustLabel,
//!     TrustLattice, UniformScorer,
//! };
//!
//! let engine = DecisionEngine::new(
//!     TrustLattice::new(),
//!     RuleTable::new(),
//!     UniformScorer,
//!     SplitConformalGate::with_quantile(0.05, 0.35).unwrap(),
//!     BanditCalibrator::default(),
//! );
//!
//! let label = TrustLabel::new(
//!     Secrecy::PersonalPrivate,
//!     Integrity::OwnerTrusted,
//!     ["owner"],
//!     false,
//! );
//!
//! let trace = engine.decide(&RouteRequest {
//!     ctx: &(),
//!     label: &label,
//!     candidates: vec![
//!         Candidate {
//!             action: "local-vault",
//!             clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
//!         },
//!         Candidate {
//!             action: "cloud-slack",
//!             clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
//!         },
//!     ],
//!     safe_fallback: Some("local-vault"),
//!     context_key: None,
//!     now_ms: 0,
//! });
//!
//! assert_eq!(
//!     trace.outcome,
//!     RouteOutcome::Routed {
//!         action: "local-vault",
//!         path: DecisionPath::ConformalCommit,
//!     }
//! );
//! assert_eq!(trace.pruned_by_privacy.len(), 1);
//! ```

pub mod agent;
pub mod calibrator;
pub mod cascade;
pub mod conformal;
pub mod engine;
pub mod lattice;
pub mod rules;
pub mod scorer;

pub use agent::{
    AgentProfile, AgentRefusal, AgentRoster, AgentRoutingContext, AgentTarget, AskOncePrompt,
    BindingKey, BindingScope, LEARNED_RULE_PRIORITY, LearnError, LearnedBinding, SpaceCandidates,
    SpaceId, TrustScope,
};
pub use calibrator::{
    BanditCalibrator, BetaPosterior, CalibrationUpdate, FeedbackEvent, HysteresisConfig,
    PromotionTarget, RulePromotionProposal, wilson_lower_bound,
};
pub use cascade::{
    CascadeOutcome, CascadeRequest, CascadeTrace, CascadedScorer, CloudRefusal, CloudTriageSink,
    CloudTriageTicket, DecidedBy, DeviceRejection, FallbackNote, FnEncoder, HardwareBudget,
    LocalNeuralCascade, LowResourceFallback, MicroCpuEmbed, PairedDevice, QuantizedEmbedding,
    QueryEncoder, RouterTier, SkipReason, TieBreaker, TierStatus, TierStep, cosine_similarity_i8,
};
pub use conformal::{AbstainReason, ConformalError, ConformalVerdict, SplitConformalGate};
pub use engine::{DecisionEngine, DecisionPath, DecisionTrace, RouteOutcome, RouteRequest};
pub use lattice::{
    Admissible, Candidate, DeclassificationGrant, DeclassificationRecord, FlowVerdict, Integrity,
    PruneReason, PrunedCandidate, Secrecy, SinkClearance, TrustLabel, TrustLattice, may_flow,
};
pub use rules::{
    AttributeMatcher, RoutingAttributes, Rule, RuleAction, RuleEvaluation, RuleMatch, RuleTable,
};
pub use scorer::{
    ActionScore, CascadeScorer, CentroidScorer, EmbeddingContext, ScoreDistribution,
    ScorerUncertainty, SemanticScorer, UniformScorer, cosine_similarity, l2_normalize,
};
