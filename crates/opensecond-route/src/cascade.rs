//! Three-tier adaptive agent routing ladder with a privacy-gated low-resource fallback.
//!
//! [`CascadedScorer`] routes one request to one agent of one Space, spending as little compute as
//! the request allows and never more than the host's [`HardwareBudget`]:
//!
//! 0. **Walls first.** The [`AgentRoster`] drops agents of other Spaces, then the
//!    [`TrustLattice`] mints [`Admissible<A>`] from what is left. A directly addressed agent is
//!    checked by [`AgentRoster::target`] and either routed or refused, never silently rerouted.
//!    Deterministic Stage 1 rules (including [`LearnedBinding`]s) then run
//!    strictly inside `Admissible<A>`.
//! 1. **Tier 0 — [`MicroCpuEmbed`]:** a compact static or quantized CPU embedding model
//!    (roughly 15 to 35 MB) encodes the query; the kernel scores it by cosine against pre-encoded
//!    agent prototypes and asks the [`SplitConformalGate`] to commit. A singleton prediction set
//!    ends the cascade here.
//! 2. **Tier 1 — [`LocalNeuralCascade`]:** a larger local embedding model re-scores the request
//!    when Tier 0 abstained or could not run. An optional local [`TieBreaker`] (a small language
//!    model) runs **only** when the latest conformal verdict was an ambiguous, multi-element
//!    prediction set, and only over that set.
//! 3. **Tier 2 — [`LowResourceFallback`]:** when nothing local committed, in this order:
//!    - [`PairedDeviceHandoff`](LowResourceFallback::PairedDeviceHandoff) to an online,
//!      owner-owned device on the encrypted mesh, when this device could not run Tier 1;
//!    - [`CloudFastTriage`](LowResourceFallback::CloudFastTriage), carrying a
//!      [`CloudTriageTicket`] whose only constructor refuses every local-only label
//!      ([`TrustLabel::is_local_only`]) and checks the strict lattice without declassification;
//!    - [`FailClosedAskOnce`](LowResourceFallback::FailClosedAskOnce) with an
//!      [`AskOncePrompt`] the host shows once; the answer becomes a deterministic Stage 1 rule.
//!
//! Model inference stays in the host: tiers reach models only through the synchronous
//! [`QueryEncoder`] and [`TieBreaker`] ports. The kernel itself performs no I/O and reads no clock.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::agent::{
    AgentRefusal, AgentRoster, AgentRoutingContext, AskOncePrompt, BindingKey, BindingScope,
    LearnedBinding, SpaceId, TrustScope,
};
use crate::calibrator::BanditCalibrator;
use crate::conformal::{AbstainReason, ConformalVerdict, SplitConformalGate};
use crate::engine::apply_shifts;
use crate::lattice::{
    Admissible, DeclassificationRecord, PruneReason, PrunedCandidate, Secrecy, SinkClearance,
    TrustLabel, TrustLattice, may_flow,
};
use crate::rules::{RuleMatch, RuleTable};
use crate::scorer::{CentroidScorer, EmbeddingContext, ScoreDistribution, SemanticScorer};

/// Compute the host can spend on this request, reported per call (no probing inside the kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareBudget {
    /// Memory the host can give a routing model right now, in megabytes.
    pub free_memory_mb: u32,
    /// Battery saver or thermal pressure: Tier 1 models are skipped, Tier 0 still runs.
    pub low_power: bool,
}

impl HardwareBudget {
    /// A budget with `free_memory_mb` and no power pressure.
    pub fn new(free_memory_mb: u32) -> Self {
        Self {
            free_memory_mb,
            low_power: false,
        }
    }

    /// A budget large enough for every tier.
    pub fn unconstrained() -> Self {
        Self::new(u32::MAX)
    }

    /// Marks the device as under power pressure.
    #[must_use]
    pub fn with_low_power(mut self, low_power: bool) -> Self {
        self.low_power = low_power;
        self
    }

    /// Returns `true` when a model of `footprint_mb` fits.
    pub fn fits(&self, footprint_mb: u32) -> bool {
        footprint_mb <= self.free_memory_mb
    }
}

/// One rung of the routing ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RouterTier {
    /// Tier 0: compact CPU embedding cosine scorer.
    MicroCpuEmbed,
    /// Tier 1: larger local embedding scorer.
    LocalNeuralCascade,
    /// Tier 1: local tie-breaker over an ambiguous prediction set.
    LocalTieBreaker,
    /// Tier 2: paired device, cloud triage, or ask once.
    LowResourceFallback,
}

impl RouterTier {
    /// Ladder level (0, 1 or 2).
    pub fn level(self) -> u8 {
        match self {
            Self::MicroCpuEmbed => 0,
            Self::LocalNeuralCascade | Self::LocalTieBreaker => 1,
            Self::LowResourceFallback => 2,
        }
    }
}

/// Host-side port to a local embedding model that encodes the query on demand.
///
/// The kernel calls [`Self::encode`] only when the tier actually runs, so a host can encode
/// lazily. Returning `None` (model not loaded, input unsupported) skips the tier.
pub trait QueryEncoder<Ctx>: Send + Sync {
    /// Stable model identifier recorded in traces (for example `"model2vec-int8"`).
    fn model_id(&self) -> &str;
    /// Resident memory the model needs, in megabytes.
    fn footprint_mb(&self) -> u32;
    /// Encodes the request into the same vector space as the tier's agent prototypes.
    fn encode(&self, ctx: &Ctx) -> Option<Vec<f32>>;
}

/// [`QueryEncoder`] backed by a closure.
pub struct FnEncoder<F> {
    model_id: String,
    footprint_mb: u32,
    encode: F,
}

impl<F> FnEncoder<F> {
    /// Wraps `encode` with its model identifier and footprint.
    pub fn new(model_id: impl Into<String>, footprint_mb: u32, encode: F) -> Self {
        Self {
            model_id: model_id.into(),
            footprint_mb,
            encode,
        }
    }
}

impl<F> fmt::Debug for FnEncoder<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnEncoder")
            .field("model_id", &self.model_id)
            .field("footprint_mb", &self.footprint_mb)
            .finish_non_exhaustive()
    }
}

impl<Ctx, F> QueryEncoder<Ctx> for FnEncoder<F>
where
    F: Fn(&Ctx) -> Option<Vec<f32>> + Send + Sync,
{
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn footprint_mb(&self) -> u32 {
        self.footprint_mb
    }
    fn encode(&self, ctx: &Ctx) -> Option<Vec<f32>> {
        (self.encode)(ctx)
    }
}

/// Symmetric INT8 embedding (`value ≈ scale * q`), as produced by quantized CPU encoders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizedEmbedding {
    /// Dequantization scale.
    pub scale: f32,
    /// Quantized components.
    pub values: Vec<i8>,
}

impl QuantizedEmbedding {
    /// Quantizes `vector` symmetrically into `[-127, 127]`. Non-finite components become zero.
    pub fn quantize(vector: &[f32]) -> Self {
        let max_abs = vector
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f32, |acc, v| acc.max(v.abs()));
        if max_abs <= 0.0 {
            return Self {
                scale: 0.0,
                values: vec![0; vector.len()],
            };
        }
        let scale = max_abs / 127.0;
        let values = vector
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    #[allow(clippy::cast_possible_truncation)]
                    let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    q
                } else {
                    0
                }
            })
            .collect();
        Self { scale, values }
    }

    /// Returns the approximate `f32` vector.
    pub fn dequantize(&self) -> Vec<f32> {
        self.values
            .iter()
            .map(|&q| f32::from(q) * self.scale)
            .collect()
    }

    /// Cosine similarity to `other`; the scales cancel, so this is pure integer arithmetic.
    pub fn cosine(&self, other: &Self) -> f64 {
        cosine_similarity_i8(&self.values, &other.values)
    }
}

/// Cosine similarity of two INT8 vectors, exact in integer arithmetic, clamped to `[-1, 1]`.
///
/// Returns `0.0` on empty slices, mismatched dimensions, or zero vectors.
pub fn cosine_similarity_i8(a: &[i8], b: &[i8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let (mut dot, mut norm_a, mut norm_b) = (0_i64, 0_i64, 0_i64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (i64::from(x), i64::from(y));
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0 || norm_b == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let cos = dot as f64 / ((norm_a as f64).sqrt() * (norm_b as f64).sqrt());
    cos.clamp(-1.0, 1.0)
}

/// Borrowed query vector adapting an encoder output to [`CentroidScorer`].
struct EncodedQuery<'a>(&'a [f32]);

impl EmbeddingContext for EncodedQuery<'_> {
    fn embedding(&self) -> Option<&[f32]> {
        Some(self.0)
    }
}

/// Encoder plus pre-encoded agent prototypes plus the gate that decides whether to commit.
struct EmbeddingStage<Ctx, A> {
    encoder: Box<dyn QueryEncoder<Ctx>>,
    index: CentroidScorer<A>,
    gate: SplitConformalGate,
}

impl<Ctx, A> EmbeddingStage<Ctx, A> {
    fn new(encoder: impl QueryEncoder<Ctx> + 'static, gate: SplitConformalGate, tag: &str) -> Self {
        let index = CentroidScorer::new().with_stage_tag(format!("{tag}:{}", encoder.model_id()));
        Self {
            encoder: Box::new(encoder),
            index,
            gate,
        }
    }

    fn debug(&self, name: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(name)
            .field("model_id", &self.encoder.model_id())
            .field("footprint_mb", &self.encoder.footprint_mb())
            .field("gate", &self.gate)
            .finish_non_exhaustive()
    }
}

macro_rules! embedding_tier_builders {
    () => {
        /// Registers a prototype vector for `agent`, encoded offline by the same model.
        #[must_use]
        pub fn with_prototype(mut self, agent: A, vector: &[f32]) -> Self {
            self.stage.index.add_prototype(agent, vector);
            self
        }

        /// Registers an INT8 prototype for `agent`.
        #[must_use]
        pub fn with_quantized_prototype(mut self, agent: A, vector: &QuantizedEmbedding) -> Self {
            self.stage.index.add_prototype(agent, &vector.dequantize());
            self
        }

        /// Sets the cosine softmax temperature (smaller sharpens).
        #[must_use]
        pub fn with_temperature(mut self, temperature: f64) -> Self {
            self.stage.index = std::mem::take(&mut self.stage.index).with_temperature(temperature);
            self
        }

        /// Model identifier of the encoder.
        pub fn model_id(&self) -> &str {
            self.stage.encoder.model_id()
        }

        /// Conformal gate of this tier.
        pub fn gate(&self) -> &SplitConformalGate {
            &self.stage.gate
        }
    };
}

/// Tier 0: compact static or quantized CPU embedding model plus cosine scoring.
///
/// Typical encoders are static-embedding or INT8 sentence models of 15 to 35 MB. The host
/// pre-encodes one or more prototype vectors per agent with the same model.
pub struct MicroCpuEmbed<Ctx, A> {
    stage: EmbeddingStage<Ctx, A>,
}

impl<Ctx, A> MicroCpuEmbed<Ctx, A> {
    /// Builds Tier 0 from an encoder and the gate fitted on its held-out scores.
    pub fn new(encoder: impl QueryEncoder<Ctx> + 'static, gate: SplitConformalGate) -> Self {
        Self {
            stage: EmbeddingStage::new(encoder, gate, "tier0"),
        }
    }

    embedding_tier_builders!();
}

impl<Ctx, A> fmt::Debug for MicroCpuEmbed<Ctx, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stage.debug("MicroCpuEmbed", f)
    }
}

/// Host-side port to a local tie-breaker model, consulted only over an ambiguous prediction set.
pub trait TieBreaker<Ctx, A>: Send + Sync {
    /// Stable model identifier recorded in traces.
    fn model_id(&self) -> &str;
    /// Resident memory the model needs, in megabytes.
    fn footprint_mb(&self) -> u32;
    /// Ranks the contenders. Probabilities for anything outside `contenders` are discarded.
    /// Returning `None` (model failed or unavailable) falls through to Tier 2.
    fn rank(&self, ctx: &Ctx, contenders: &Admissible<A>) -> Option<ScoreDistribution<A>>;
}

struct TieBreakerStage<Ctx, A> {
    model: Box<dyn TieBreaker<Ctx, A>>,
    gate: SplitConformalGate,
}

/// Tier 1: larger local embedding model plus an optional local tie-breaker.
pub struct LocalNeuralCascade<Ctx, A> {
    stage: EmbeddingStage<Ctx, A>,
    tie_breaker: Option<TieBreakerStage<Ctx, A>>,
}

impl<Ctx, A> LocalNeuralCascade<Ctx, A> {
    /// Builds Tier 1 from a local embedding encoder and its fitted gate.
    pub fn new(encoder: impl QueryEncoder<Ctx> + 'static, gate: SplitConformalGate) -> Self {
        Self {
            stage: EmbeddingStage::new(encoder, gate, "tier1"),
            tie_breaker: None,
        }
    }

    /// Adds the tie-breaker and the gate fitted on its scores.
    #[must_use]
    pub fn with_tie_breaker(
        mut self,
        model: impl TieBreaker<Ctx, A> + 'static,
        gate: SplitConformalGate,
    ) -> Self {
        self.tie_breaker = Some(TieBreakerStage {
            model: Box::new(model),
            gate,
        });
        self
    }

    embedding_tier_builders!();
}

impl<Ctx, A> fmt::Debug for LocalNeuralCascade<Ctx, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stage.debug("LocalNeuralCascade", f)?;
        if let Some(tb) = &self.tie_breaker {
            write!(f, " + tie-breaker {}", tb.model.model_id())?;
        }
        Ok(())
    }
}

/// A cloud triage service the host may use for cloud-allowed requests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloudTriageSink<P: Ord = String> {
    /// Identifier of the service, recorded in the ticket.
    pub sink_id: String,
    /// Its clearance. It must declare `allows_cloud = true`.
    pub clearance: SinkClearance<P>,
}

/// A device the owner has paired over the encrypted mesh, as reported by the host for this call.
// Four independent facts the host reports per call; an enum would hide which one failed.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedDevice<P: Ord = String> {
    /// Stable device identifier.
    pub device_id: String,
    /// Principal owning the device; must be a reader of the request.
    pub owner: P,
    /// The device belongs to the owner (not a shared or borrowed machine).
    pub owner_owned: bool,
    /// The device is reachable right now.
    pub online: bool,
    /// The link to it is end-to-end encrypted.
    pub mesh_encrypted: bool,
    /// The device can run the local routing tiers.
    pub has_local_router: bool,
}

/// Why a paired device was not used for a handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceRejection {
    /// Not owned by the owner.
    NotOwnerOwned,
    /// Not reachable.
    Offline,
    /// The link is not end-to-end encrypted.
    MeshNotEncrypted,
    /// The device cannot run the local routing tiers.
    NoLocalRouter,
    /// The lattice refused the flow to the device owner.
    Lattice(PruneReason),
}

impl<P: Ord + Clone> PairedDevice<P> {
    /// Checks the device for a handoff of `label`.
    ///
    /// # Errors
    ///
    /// Returns the first [`DeviceRejection`] that applies.
    pub fn admit(&self, label: &TrustLabel<P>) -> Result<(), DeviceRejection> {
        if !self.owner_owned {
            return Err(DeviceRejection::NotOwnerOwned);
        }
        if !self.online {
            return Err(DeviceRejection::Offline);
        }
        if !self.mesh_encrypted {
            return Err(DeviceRejection::MeshNotEncrypted);
        }
        if !self.has_local_router {
            return Err(DeviceRejection::NoLocalRouter);
        }
        let sink = SinkClearance::new(Secrecy::PersonalPrivate, false, self.owner.clone());
        may_flow(label, &sink).map_err(DeviceRejection::Lattice)
    }
}

/// Why cloud triage was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CloudRefusal {
    /// The label is local-only ([`TrustLabel::is_local_only`]).
    LocalOnlyLabel,
    /// The configured sink does not declare itself as cloud.
    SinkNotCloud,
    /// The strict lattice (no declassification) refused the flow.
    Lattice(PruneReason),
}

/// Proof that a request may be sent to cloud triage.
///
/// Minted only inside the cascade, and only for labels that are not local-only and pass the strict
/// lattice without declassification. It cannot be built or deserialized outside the crate:
///
/// ```compile_fail
/// use opensecond_route::{CloudTriageTicket, Secrecy};
///
/// let forged = CloudTriageTicket { sink_id: "cloud".into(), secrecy: Secrecy::PersonalPrivate };
/// # let _ = forged;
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CloudTriageTicket {
    sink_id: String,
    secrecy: Secrecy,
}

impl CloudTriageTicket {
    fn mint<P: Ord>(
        label: &TrustLabel<P>,
        sink: &CloudTriageSink<P>,
    ) -> Result<Self, CloudRefusal> {
        if label.is_local_only() {
            return Err(CloudRefusal::LocalOnlyLabel);
        }
        if !sink.clearance.allows_cloud {
            return Err(CloudRefusal::SinkNotCloud);
        }
        may_flow(label, &sink.clearance).map_err(CloudRefusal::Lattice)?;
        Ok(Self {
            sink_id: sink.sink_id.clone(),
            secrecy: label.secrecy,
        })
    }

    /// The triage service the request may go to.
    pub fn sink_id(&self) -> &str {
        &self.sink_id
    }

    /// Secrecy of the request the ticket was minted for.
    pub fn secrecy(&self) -> Secrecy {
        self.secrecy
    }
}

/// Tier 2 outcome when no local tier committed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum LowResourceFallback<A> {
    /// Send the request to cloud triage. Only reachable with a [`CloudTriageTicket`].
    CloudFastTriage {
        /// Proof the label allows it.
        ticket: CloudTriageTicket,
        /// Admissible agents the triage may choose from.
        candidates: Vec<A>,
    },
    /// Hand the request to an owner-owned paired device over the encrypted mesh.
    PairedDeviceHandoff {
        /// Device to hand off to.
        device_id: String,
        /// Admissible agents the device may choose from.
        candidates: Vec<A>,
    },
    /// Ask the user once; the answer becomes a deterministic rule for this chat or sender.
    FailClosedAskOnce(AskOncePrompt<A>),
}

/// Audit note on a Tier 2 option that was considered and not taken.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum FallbackNote {
    /// A paired device was rejected.
    DeviceRejected {
        /// Device identifier.
        device_id: String,
        /// Why.
        reason: DeviceRejection,
    },
    /// Paired devices were not considered because this device ran Tier 1 itself.
    HandoffNotNeeded,
    /// Cloud triage was refused.
    CloudRefused(CloudRefusal),
}

/// Why a tier did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkipReason {
    /// The host configured no model for this tier.
    NotConfigured,
    /// The model does not fit the [`HardwareBudget`].
    OverBudget {
        /// Memory the model needs.
        footprint_mb: u32,
        /// Memory available.
        free_memory_mb: u32,
    },
    /// The device is under power pressure.
    LowPower,
    /// The model returned no output.
    ModelUnavailable,
    /// The tie-breaker was not needed: the latest prediction set was not ambiguous.
    NotAmbiguous,
}

/// What happened at one tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TierStatus {
    /// The tier committed to one agent.
    Committed,
    /// The tier ran and its gate abstained.
    Abstained(AbstainReason),
    /// The tier did not run.
    Skipped(SkipReason),
}

/// Audit entry for one tier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierStep {
    /// Which tier.
    pub tier: RouterTier,
    /// Model consulted, when one was configured.
    pub model_id: Option<String>,
    /// What happened.
    pub status: TierStatus,
}

/// Who made a routing decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecidedBy {
    /// The user addressed the agent directly.
    DirectAddress,
    /// A deterministic Stage 1 rule (host rule or learned binding).
    Rule {
        /// Identifier of the rule.
        rule_id: String,
    },
    /// A model tier.
    Tier(RouterTier),
}

/// Terminal outcome of [`CascadedScorer::route`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum CascadeOutcome<A: fmt::Debug> {
    /// One admissible, in-Space agent.
    Routed {
        /// Chosen agent.
        agent: A,
        /// What decided it.
        decided_by: DecidedBy,
    },
    /// Tier 2 fallback.
    Fallback(LowResourceFallback<A>),
    /// The directly addressed agent was refused.
    Refused(AgentRefusal<A>),
    /// No agent may receive the request.
    Denied {
        /// Why.
        reason: String,
    },
}

/// Full audit record of one cascade call.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CascadeTrace<A: fmt::Debug> {
    /// Final outcome.
    pub outcome: CascadeOutcome<A>,
    /// Agents of other Spaces, kept out before Stage 0.
    pub cross_space_excluded: Vec<A>,
    /// In-Space agents removed by Stage 0.
    pub pruned_by_privacy: Vec<PrunedCandidate<A>>,
    /// Declassification grants exercised in Stage 0.
    pub declassifications_used: Vec<DeclassificationRecord>,
    /// Agents left after Stage 0 and Stage 1 exclusions.
    pub admissible_count: usize,
    /// Stage 1 rule that committed, if any.
    pub matched_rule: Option<RuleMatch<A>>,
    /// Stage 1 rules that tried to force an inadmissible agent.
    pub blocked_rules: Vec<String>,
    /// One entry per tier considered, in order.
    pub steps: Vec<TierStep>,
    /// Whether the tie-breaker model was called.
    pub tie_breaker_invoked: bool,
    /// Latest score distribution, if any tier ran.
    pub scores: Option<ScoreDistribution<A>>,
    /// Latest conformal prediction set.
    pub conformal_set: Vec<A>,
    /// Tier 2 options considered and not taken.
    pub fallback_notes: Vec<FallbackNote>,
}

impl<A: fmt::Debug> CascadeTrace<A> {
    fn new(cross_space_excluded: Vec<A>) -> Self {
        Self {
            outcome: CascadeOutcome::Denied {
                reason: String::new(),
            },
            cross_space_excluded,
            pruned_by_privacy: Vec::new(),
            declassifications_used: Vec::new(),
            admissible_count: 0,
            matched_rule: None,
            blocked_rules: Vec::new(),
            steps: Vec::new(),
            tie_breaker_invoked: false,
            scores: None,
            conformal_set: Vec::new(),
            fallback_notes: Vec::new(),
        }
    }

    fn finish(mut self, outcome: CascadeOutcome<A>) -> Self {
        self.outcome = outcome;
        self
    }

    fn deny(self, reason: &str) -> Self {
        self.finish(CascadeOutcome::Denied {
            reason: reason.to_string(),
        })
    }

    fn step(&mut self, tier: RouterTier, model_id: Option<&str>, status: TierStatus) {
        self.steps.push(TierStep {
            tier,
            model_id: model_id.map(str::to_string),
            status,
        });
    }

    /// The routed agent, if the cascade committed.
    pub fn routed_agent(&self) -> Option<&A> {
        match &self.outcome {
            CascadeOutcome::Routed { agent, .. } => Some(agent),
            _ => None,
        }
    }
}

/// Input for one [`CascadedScorer::route`] call.
#[derive(Clone, Debug)]
pub struct CascadeRequest<'a, Ctx, A, P: Ord = String> {
    /// Request context; its Space and trust scope must match `space` and `label`.
    pub ctx: &'a Ctx,
    /// Stage 0 label of the request.
    pub label: &'a TrustLabel<P>,
    /// Space the request arrived in.
    pub space: &'a SpaceId,
    /// Agent the user addressed directly, if any.
    pub addressed: Option<&'a A>,
    /// Compute the host can spend now.
    pub budget: HardwareBudget,
    /// Paired devices and their current state.
    pub paired_devices: &'a [PairedDevice<P>],
    /// Optional context key for bandit shifts.
    pub context_key: Option<&'a str>,
    /// Caller-supplied timestamp in milliseconds.
    pub now_ms: i64,
}

/// Three-tier adaptive agent router. See the [module documentation](self).
pub struct CascadedScorer<Ctx, A: Clone + Ord, P: Ord = String> {
    lattice: TrustLattice<P>,
    roster: AgentRoster<A, P>,
    rules: RuleTable<Ctx, A>,
    tier0: Option<MicroCpuEmbed<Ctx, A>>,
    tier1: Option<LocalNeuralCascade<Ctx, A>>,
    cloud_triage: Option<CloudTriageSink<P>>,
    calibrator: BanditCalibrator<A>,
    ask_scope: BindingScope,
}

impl<Ctx, A, P> fmt::Debug for CascadedScorer<Ctx, A, P>
where
    A: Clone + Ord + fmt::Debug,
    P: Ord + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CascadedScorer")
            .field("lattice", &self.lattice)
            .field("roster", &self.roster)
            .field("rules", &self.rules)
            .field("tier0", &self.tier0)
            .field("tier1", &self.tier1)
            .field("cloud_triage", &self.cloud_triage)
            .field("ask_scope", &self.ask_scope)
            .finish_non_exhaustive()
    }
}

impl<Ctx, A, P> CascadedScorer<Ctx, A, P>
where
    Ctx: AgentRoutingContext,
    A: Clone + Ord + fmt::Debug + Send + Sync,
    P: Ord + Clone,
{
    /// Builds a cascade with no rules, no model tiers, and no cloud triage.
    ///
    /// With no tiers configured every non-rule request ends in Tier 2.
    pub fn new(lattice: TrustLattice<P>, roster: AgentRoster<A, P>) -> Self {
        Self {
            lattice,
            roster,
            rules: RuleTable::new(),
            tier0: None,
            tier1: None,
            cloud_triage: None,
            calibrator: BanditCalibrator::default(),
            ask_scope: BindingScope::Chat,
        }
    }

    /// Sets the Stage 1 rules.
    #[must_use]
    pub fn with_rules(mut self, rules: RuleTable<Ctx, A>) -> Self {
        self.rules = rules;
        self
    }

    /// Sets Tier 0.
    #[must_use]
    pub fn with_tier0(mut self, tier: MicroCpuEmbed<Ctx, A>) -> Self {
        self.tier0 = Some(tier);
        self
    }

    /// Sets Tier 1.
    #[must_use]
    pub fn with_tier1(mut self, tier: LocalNeuralCascade<Ctx, A>) -> Self {
        self.tier1 = Some(tier);
        self
    }

    /// Sets the cloud triage service used for cloud-allowed requests.
    #[must_use]
    pub fn with_cloud_triage(mut self, sink: CloudTriageSink<P>) -> Self {
        self.cloud_triage = Some(sink);
        self
    }

    /// Sets what an ask-once answer binds to (default [`BindingScope::Chat`]).
    #[must_use]
    pub fn with_ask_scope(mut self, scope: BindingScope) -> Self {
        self.ask_scope = scope;
        self
    }

    /// The agent roster.
    pub fn roster(&self) -> &AgentRoster<A, P> {
        &self.roster
    }

    /// Mutable agent roster.
    pub fn roster_mut(&mut self) -> &mut AgentRoster<A, P> {
        &mut self.roster
    }

    /// The Stage 1 rules.
    pub fn rules(&self) -> &RuleTable<Ctx, A> {
        &self.rules
    }

    /// Mutable Stage 1 rules.
    pub fn rules_mut(&mut self) -> &mut RuleTable<Ctx, A> {
        &mut self.rules
    }

    /// Mutable bandit calibrator whose shifts apply to every tier's scores.
    pub fn calibrator_mut(&mut self) -> &mut BanditCalibrator<A> {
        &mut self.calibrator
    }

    /// Saves a user's once-only pick as a Stage 1 rule. Returns `true` if it replaced one.
    pub fn learn(&mut self, binding: LearnedBinding<A>) -> bool
    where
        Ctx: 'static,
    {
        self.rules.learn_binding(binding)
    }

    /// Routes one request down the ladder and returns its audit trace.
    #[allow(clippy::too_many_lines)]
    pub fn route(&self, req: &CascadeRequest<'_, Ctx, A, P>) -> CascadeTrace<A> {
        let split = self.roster.in_space(req.space);
        let mut trace = CascadeTrace::new(split.cross_space);

        // The context feeds Stage 1 rules; it must describe the same Space and label.
        let trust = TrustScope::of(req.label);
        if req.ctx.space() != Some(req.space) || req.ctx.trust_scope() != Some(trust) {
            return trace.deny("request context disagrees with the request's Space or label");
        }

        // Stage 0 over in-Space agents only.
        let admissible = self.lattice.admit(req.label, split.candidates, req.now_ms);
        trace.pruned_by_privacy = admissible.pruned().to_vec();
        trace.declassifications_used = admissible.declassifications().to_vec();

        if let Some(addressed) = req.addressed {
            trace.admissible_count = admissible.len();
            let outcome =
                match self
                    .roster
                    .target(&self.lattice, req.label, req.space, addressed, req.now_ms)
                {
                    Ok(target) => CascadeOutcome::Routed {
                        agent: target.into_agent(),
                        decided_by: DecidedBy::DirectAddress,
                    },
                    Err(refusal) => CascadeOutcome::Refused(refusal),
                };
            return trace.finish(outcome);
        }

        if admissible.is_empty() {
            return trace.deny("no agent of this Space satisfied the trust lattice");
        }

        // Stage 1.
        let rule_eval = self.rules.evaluate(req.ctx, &admissible);
        trace
            .blocked_rules
            .clone_from(&rule_eval.blocked_forced_rules);
        if let Some(matched) = rule_eval.forced {
            trace.admissible_count = admissible.len();
            let outcome = CascadeOutcome::Routed {
                agent: matched.action.clone(),
                decided_by: DecidedBy::Rule {
                    rule_id: matched.rule_id.clone(),
                },
            };
            trace.matched_rule = Some(matched);
            return trace.finish(outcome);
        }
        let active = if rule_eval.excluded.is_empty() {
            admissible
        } else {
            admissible.retain_subset(|a| !rule_eval.excluded.contains(a))
        };
        trace.admissible_count = active.len();
        if active.is_empty() {
            return trace.deny("every admissible agent was excluded by Stage 1 rules");
        }

        let shift = |scope: &Admissible<A>, dist: ScoreDistribution<A>| {
            apply_shifts(
                scope,
                dist,
                &rule_eval.boosts,
                &self.calibrator,
                req.context_key,
            )
        };

        // Latest abstention: (reason, prediction set).
        let mut last: Option<(AbstainReason, Vec<A>)> = None;

        // Tier 0.
        if let Some(agent) = run_embedding_tier(
            RouterTier::MicroCpuEmbed,
            self.tier0.as_ref().map(|t| &t.stage),
            req,
            &active,
            &shift,
            &mut trace,
            &mut last,
        ) {
            return trace.finish(CascadeOutcome::Routed {
                agent,
                decided_by: DecidedBy::Tier(RouterTier::MicroCpuEmbed),
            });
        }

        // Tier 1 embedding.
        let tier1_stage = self.tier1.as_ref().map(|t| &t.stage);
        let steps_before = trace.steps.len();
        if let Some(agent) = run_embedding_tier(
            RouterTier::LocalNeuralCascade,
            tier1_stage,
            req,
            &active,
            &shift,
            &mut trace,
            &mut last,
        ) {
            return trace.finish(CascadeOutcome::Routed {
                agent,
                decided_by: DecidedBy::Tier(RouterTier::LocalNeuralCascade),
            });
        }
        let mut tier1_ran = matches!(
            trace.steps.get(steps_before).map(|s| s.status),
            Some(TierStatus::Abstained(_))
        );

        // Tier 1 tie-breaker, only over an ambiguous prediction set.
        if let Some(tb) = self.tier1.as_ref().and_then(|t| t.tie_breaker.as_ref()) {
            let model_id = Some(tb.model.model_id());
            let ambiguous = match &last {
                Some((AbstainReason::AmbiguousPredictionSet, set)) if set.len() >= 2 => {
                    Some(set.clone())
                }
                _ => None,
            };
            let footprint = tb.model.footprint_mb();
            match ambiguous {
                None => trace.step(
                    RouterTier::LocalTieBreaker,
                    model_id,
                    TierStatus::Skipped(SkipReason::NotAmbiguous),
                ),
                Some(_) if req.budget.low_power => trace.step(
                    RouterTier::LocalTieBreaker,
                    model_id,
                    TierStatus::Skipped(SkipReason::LowPower),
                ),
                Some(_) if !req.budget.fits(footprint) => trace.step(
                    RouterTier::LocalTieBreaker,
                    model_id,
                    TierStatus::Skipped(SkipReason::OverBudget {
                        footprint_mb: footprint,
                        free_memory_mb: req.budget.free_memory_mb,
                    }),
                ),
                Some(set) => {
                    let contenders = active.retain_subset(|a| set.contains(a));
                    trace.tie_breaker_invoked = true;
                    match tb.model.rank(req.ctx, &contenders) {
                        None => trace.step(
                            RouterTier::LocalTieBreaker,
                            model_id,
                            TierStatus::Skipped(SkipReason::ModelUnavailable),
                        ),
                        Some(raw) => {
                            tier1_ran = true;
                            let pairs: Vec<(A, f64)> = raw
                                .scores
                                .iter()
                                .map(|s| (s.action.clone(), s.probability))
                                .collect();
                            let dist = shift(
                                &contenders,
                                ScoreDistribution::from_probabilities(
                                    &contenders,
                                    &pairs,
                                    raw.stage_tag.clone(),
                                    raw.uncertainty.forced_syntax_fraction,
                                    raw.uncertainty.calibrated,
                                ),
                            );
                            let verdict = tb.gate.evaluate(&dist);
                            trace.scores = Some(dist);
                            if let Some(agent) = record_verdict(
                                RouterTier::LocalTieBreaker,
                                model_id,
                                verdict,
                                &mut trace,
                                &mut last,
                            ) {
                                return trace.finish(CascadeOutcome::Routed {
                                    agent,
                                    decided_by: DecidedBy::Tier(RouterTier::LocalTieBreaker),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Tier 2.
        let candidates = fallback_options(&active, trace.scores.as_ref(), last.as_ref());
        let fallback = self.fallback(req, tier1_ran, candidates, &mut trace);
        trace.finish(CascadeOutcome::Fallback(fallback))
    }

    fn fallback(
        &self,
        req: &CascadeRequest<'_, Ctx, A, P>,
        tier1_ran: bool,
        candidates: Vec<A>,
        trace: &mut CascadeTrace<A>,
    ) -> LowResourceFallback<A> {
        if tier1_ran {
            if !req.paired_devices.is_empty() {
                trace.fallback_notes.push(FallbackNote::HandoffNotNeeded);
            }
        } else {
            for device in req.paired_devices {
                match device.admit(req.label) {
                    Ok(()) => {
                        return LowResourceFallback::PairedDeviceHandoff {
                            device_id: device.device_id.clone(),
                            candidates,
                        };
                    }
                    Err(reason) => trace.fallback_notes.push(FallbackNote::DeviceRejected {
                        device_id: device.device_id.clone(),
                        reason,
                    }),
                }
            }
        }

        if let Some(sink) = &self.cloud_triage {
            match CloudTriageTicket::mint(req.label, sink) {
                Ok(ticket) => {
                    return LowResourceFallback::CloudFastTriage { ticket, candidates };
                }
                Err(refusal) => trace
                    .fallback_notes
                    .push(FallbackNote::CloudRefused(refusal)),
            }
        }

        LowResourceFallback::FailClosedAskOnce(AskOncePrompt {
            space: req.space.clone(),
            trust: TrustScope::of(req.label),
            key: BindingKey::from_context(self.ask_scope, req.ctx),
            options: candidates,
        })
    }
}

/// Runs one embedding tier; returns the agent if its gate committed.
fn run_embedding_tier<Ctx, A, P>(
    tier: RouterTier,
    stage: Option<&EmbeddingStage<Ctx, A>>,
    req: &CascadeRequest<'_, Ctx, A, P>,
    active: &Admissible<A>,
    shift: &impl Fn(&Admissible<A>, ScoreDistribution<A>) -> ScoreDistribution<A>,
    trace: &mut CascadeTrace<A>,
    last: &mut Option<(AbstainReason, Vec<A>)>,
) -> Option<A>
where
    A: Clone + Ord + fmt::Debug + Send + Sync,
    P: Ord,
{
    let Some(stage) = stage else {
        trace.step(tier, None, TierStatus::Skipped(SkipReason::NotConfigured));
        return None;
    };
    let model_id = Some(stage.encoder.model_id());
    let footprint = stage.encoder.footprint_mb();
    if tier.level() >= 1 && req.budget.low_power {
        trace.step(tier, model_id, TierStatus::Skipped(SkipReason::LowPower));
        return None;
    }
    if !req.budget.fits(footprint) {
        trace.step(
            tier,
            model_id,
            TierStatus::Skipped(SkipReason::OverBudget {
                footprint_mb: footprint,
                free_memory_mb: req.budget.free_memory_mb,
            }),
        );
        return None;
    }
    let Some(query) = stage.encoder.encode(req.ctx) else {
        trace.step(
            tier,
            model_id,
            TierStatus::Skipped(SkipReason::ModelUnavailable),
        );
        return None;
    };
    let dist = shift(active, stage.index.score(&EncodedQuery(&query), active));
    let verdict = stage.gate.evaluate(&dist);
    trace.scores = Some(dist);
    record_verdict(tier, model_id, verdict, trace, last)
}

fn record_verdict<A: Clone + fmt::Debug>(
    tier: RouterTier,
    model_id: Option<&str>,
    verdict: ConformalVerdict<A>,
    trace: &mut CascadeTrace<A>,
    last: &mut Option<(AbstainReason, Vec<A>)>,
) -> Option<A> {
    match verdict {
        ConformalVerdict::Commit(agent) => {
            trace.conformal_set = vec![agent.clone()];
            trace.step(tier, model_id, TierStatus::Committed);
            Some(agent)
        }
        ConformalVerdict::Abstain {
            prediction_set,
            reason,
        } => {
            trace.conformal_set.clone_from(&prediction_set);
            trace.step(tier, model_id, TierStatus::Abstained(reason));
            *last = Some((reason, prediction_set));
            None
        }
    }
}

/// Options offered by Tier 2: the latest non-empty prediction set, else every active agent
/// ranked by the latest scores.
fn fallback_options<A: Clone + PartialEq>(
    active: &Admissible<A>,
    scores: Option<&ScoreDistribution<A>>,
    last: Option<&(AbstainReason, Vec<A>)>,
) -> Vec<A> {
    if let Some((_, set)) = last
        && !set.is_empty()
    {
        return set.iter().filter(|a| active.contains(a)).cloned().collect();
    }
    let mut ranked: Vec<A> = scores
        .map(|dist| {
            dist.scores
                .iter()
                .map(|s| s.action.clone())
                .filter(|a| active.contains(a))
                .collect()
        })
        .unwrap_or_default();
    for agent in active {
        if !ranked.contains(agent) {
            ranked.push(agent.clone());
        }
    }
    ranked
}
