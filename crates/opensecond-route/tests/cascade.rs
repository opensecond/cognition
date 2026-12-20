//! Behavioural and adversarial privacy tests for the three-tier agent cascade.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use opensecond_route::{
    Admissible, AgentProfile, AgentRefusal, AgentRoster, AgentRoutingContext, AttributeMatcher,
    CascadeOutcome, CascadeRequest, CascadeTrace, CascadedScorer, CloudRefusal, CloudTriageSink,
    DecidedBy, DeclassificationGrant, DeviceRejection, FallbackNote, FnEncoder, HardwareBudget,
    Integrity, LocalNeuralCascade, LowResourceFallback, MicroCpuEmbed, PairedDevice, PruneReason,
    QuantizedEmbedding, RouterTier, RoutingAttributes, Rule, RuleAction, RuleTable,
    ScoreDistribution, Secrecy, SinkClearance, SkipReason, SpaceId, SplitConformalGate, TieBreaker,
    TierStatus, TrustLabel, TrustLattice, TrustScope, cosine_similarity_i8,
};

type Agent = &'static str;

const BILLS: Agent = "bill-fighter";
const APPEALS: Agent = "insurance-appeals";
const CLOUD_SUMMARY: Agent = "cloud-summarizer";
const INVOICES: Agent = "invoice-chaser";

#[derive(Clone, Debug)]
struct Msg {
    space: SpaceId,
    trust: TrustScope,
    source: &'static str,
    channel: &'static str,
    sender: &'static str,
    tier0: Option<Vec<f32>>,
    tier1: Option<Vec<f32>>,
}

impl RoutingAttributes for Msg {
    fn source(&self) -> Option<&str> {
        Some(self.source)
    }
    fn channel(&self) -> Option<&str> {
        Some(self.channel)
    }
    fn sender(&self) -> Option<&str> {
        Some(self.sender)
    }
}

impl AgentRoutingContext for Msg {
    fn space(&self) -> Option<&SpaceId> {
        Some(&self.space)
    }
    fn trust_scope(&self) -> Option<TrustScope> {
        Some(self.trust)
    }
}

fn health() -> SpaceId {
    SpaceId::new("health")
}

fn local_label() -> TrustLabel<&'static str> {
    TrustLabel::new(
        Secrecy::PersonalPrivate,
        Integrity::OwnerTrusted,
        ["owner"],
        false,
    )
}

fn cloud_label() -> TrustLabel<&'static str> {
    TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true)
}

fn msg(label: &TrustLabel<&'static str>, channel: &'static str) -> Msg {
    Msg {
        space: health(),
        trust: TrustScope::of(label),
        source: "whatsapp",
        channel,
        sender: "clinic",
        tier0: None,
        tier1: None,
    }
}

fn roster() -> AgentRoster<Agent, &'static str> {
    let local = SinkClearance::new(Secrecy::PersonalPrivate, false, "owner");
    AgentRoster::new()
        .with_agent(AgentProfile::new(
            BILLS,
            "Medical Bill Fighter",
            health(),
            local.clone(),
        ))
        .with_agent(AgentProfile::new(
            APPEALS,
            "Insurance Appeals",
            health(),
            local.clone(),
        ))
        .with_agent(AgentProfile::new(
            CLOUD_SUMMARY,
            "Cloud Summarizer",
            health(),
            SinkClearance::new(Secrecy::PersonalPrivate, true, "owner"),
        ))
        .with_agent(AgentProfile::new(
            INVOICES,
            "Invoice Chaser",
            SpaceId::new("business"),
            local,
        ))
}

fn counter() -> Arc<AtomicUsize> {
    Arc::new(AtomicUsize::new(0))
}

fn calls(c: &Arc<AtomicUsize>) -> usize {
    c.load(Ordering::SeqCst)
}

/// Agents BILLS=[1,0,0], APPEALS=[0,1,0], CLOUD=[0,0,1]; the cross-Space agent gets a prototype
/// identical to BILLS to prove the Space wall, not the scorer, keeps it out.
fn tier0(calls: Arc<AtomicUsize>, footprint_mb: u32) -> MicroCpuEmbed<Msg, Agent> {
    let encoder = FnEncoder::new("model2vec-int8", footprint_mb, move |m: &Msg| {
        calls.fetch_add(1, Ordering::SeqCst);
        m.tier0.clone()
    });
    // p >= 0.40 enters the prediction set.
    MicroCpuEmbed::new(
        encoder,
        SplitConformalGate::with_quantile(0.1, 0.60).unwrap(),
    )
    .with_temperature(0.1)
    .with_prototype(BILLS, &[1.0, 0.0, 0.0])
    .with_prototype(APPEALS, &[0.0, 1.0, 0.0])
    .with_prototype(CLOUD_SUMMARY, &[0.0, 0.0, 1.0])
    .with_prototype(INVOICES, &[1.0, 0.0, 0.0])
}

struct CountingTieBreaker {
    calls: Arc<AtomicUsize>,
    favourite: Agent,
}

impl TieBreaker<Msg, Agent> for CountingTieBreaker {
    fn model_id(&self) -> &'static str {
        "local-slm-1.7b"
    }
    fn footprint_mb(&self) -> u32 {
        1_200
    }
    fn rank(&self, _ctx: &Msg, contenders: &Admissible<Agent>) -> Option<ScoreDistribution<Agent>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // Tries to smuggle in agents outside the contenders; they must be discarded.
        Some(ScoreDistribution::from_probabilities(
            contenders,
            &[
                (self.favourite, 0.90),
                (INVOICES, 50.0),
                (CLOUD_SUMMARY, 50.0),
            ],
            "tie-breaker",
            0.0,
            true,
        ))
    }
}

fn tier1(
    encoder_calls: Arc<AtomicUsize>,
    tie_calls: Arc<AtomicUsize>,
    favourite: Agent,
) -> LocalNeuralCascade<Msg, Agent> {
    let encoder = FnEncoder::new("local-embed-300m", 300, move |m: &Msg| {
        encoder_calls.fetch_add(1, Ordering::SeqCst);
        m.tier1.clone()
    });
    LocalNeuralCascade::new(
        encoder,
        SplitConformalGate::with_quantile(0.1, 0.60).unwrap(),
    )
    .with_temperature(0.1)
    .with_prototype(BILLS, &[1.0, 0.0, 0.0])
    .with_prototype(APPEALS, &[0.0, 1.0, 0.0])
    .with_prototype(CLOUD_SUMMARY, &[0.0, 0.0, 1.0])
    .with_tie_breaker(
        CountingTieBreaker {
            calls: tie_calls,
            favourite,
        },
        SplitConformalGate::with_quantile(0.1, 0.35).unwrap(),
    )
}

fn cloud_sink() -> CloudTriageSink<&'static str> {
    CloudTriageSink {
        sink_id: "fast-triage".to_string(),
        clearance: SinkClearance::new(Secrecy::PersonalPrivate, true, "owner"),
    }
}

fn device(id: &str) -> PairedDevice<&'static str> {
    PairedDevice {
        device_id: id.to_string(),
        owner: "owner",
        owner_owned: true,
        online: true,
        mesh_encrypted: true,
        has_local_router: true,
    }
}

fn route(
    cascade: &CascadedScorer<Msg, Agent, &'static str>,
    ctx: &Msg,
    label: &TrustLabel<&'static str>,
    budget: HardwareBudget,
    devices: &[PairedDevice<&'static str>],
    addressed: Option<&Agent>,
) -> CascadeTrace<Agent> {
    cascade.route(&CascadeRequest {
        ctx,
        label,
        space: &health(),
        addressed,
        budget,
        paired_devices: devices,
        context_key: None,
        now_ms: 1_500,
    })
}

const AMBIGUOUS: [f32; 3] = [1.0, 1.0, 0.0];

#[test]
fn tier0_high_confidence_skips_tier1_and_tie_breaker() {
    let (t0, e1, tb) = (counter(), counter(), counter());
    let cascade = CascadedScorer::new(TrustLattice::new(), roster())
        .with_tier0(tier0(Arc::clone(&t0), 30))
        .with_tier1(tier1(Arc::clone(&e1), Arc::clone(&tb), APPEALS));
    let label = local_label();
    let mut m = msg(&label, "chat-1");
    m.tier0 = Some(vec![0.98, 0.05, 0.0]);
    m.tier1 = Some(AMBIGUOUS.to_vec());

    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::unconstrained(),
        &[],
        None,
    );
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Routed {
            agent: BILLS,
            decided_by: DecidedBy::Tier(RouterTier::MicroCpuEmbed),
        }
    );
    assert_eq!((calls(&t0), calls(&e1), calls(&tb)), (1, 0, 0));
    assert!(!trace.tie_breaker_invoked);
    assert_eq!(trace.steps.len(), 1);
    assert_eq!(trace.cross_space_excluded, vec![INVOICES]);
}

#[test]
fn borderline_tier0_escalates_and_ambiguous_tier1_invokes_tie_breaker() {
    let (t0, e1, tb) = (counter(), counter(), counter());
    let cascade = CascadedScorer::new(TrustLattice::new(), roster())
        .with_tier0(tier0(Arc::clone(&t0), 30))
        .with_tier1(tier1(Arc::clone(&e1), Arc::clone(&tb), APPEALS));
    let label = local_label();
    let mut m = msg(&label, "chat-1");
    m.tier0 = Some(AMBIGUOUS.to_vec());
    m.tier1 = Some(AMBIGUOUS.to_vec());

    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::unconstrained(),
        &[],
        None,
    );
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Routed {
            agent: APPEALS,
            decided_by: DecidedBy::Tier(RouterTier::LocalTieBreaker),
        }
    );
    assert_eq!((calls(&t0), calls(&e1), calls(&tb)), (1, 1, 1));
    assert!(trace.tie_breaker_invoked);
    let tiers: Vec<_> = trace.steps.iter().map(|s| (s.tier, s.status)).collect();
    assert_eq!(
        tiers,
        vec![
            (
                RouterTier::MicroCpuEmbed,
                TierStatus::Abstained(opensecond_route::AbstainReason::AmbiguousPredictionSet)
            ),
            (
                RouterTier::LocalNeuralCascade,
                TierStatus::Abstained(opensecond_route::AbstainReason::AmbiguousPredictionSet)
            ),
            (RouterTier::LocalTieBreaker, TierStatus::Committed),
        ]
    );
    // Smuggled agents never reach the tie-breaker's distribution.
    let scored: Vec<_> = trace
        .scores
        .as_ref()
        .unwrap()
        .scores
        .iter()
        .map(|s| s.action)
        .collect();
    assert!(scored.iter().all(|a| *a == BILLS || *a == APPEALS));
}

#[test]
fn confident_tier1_never_calls_tie_breaker() {
    let (t0, e1, tb) = (counter(), counter(), counter());
    let cascade = CascadedScorer::new(TrustLattice::new(), roster())
        .with_tier0(tier0(Arc::clone(&t0), 30))
        .with_tier1(tier1(Arc::clone(&e1), Arc::clone(&tb), BILLS));
    let label = local_label();
    let mut m = msg(&label, "chat-1");
    m.tier0 = Some(AMBIGUOUS.to_vec());
    m.tier1 = Some(vec![0.0, 1.0, 0.0]);

    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::unconstrained(),
        &[],
        None,
    );
    assert_eq!(trace.routed_agent(), Some(&APPEALS));
    assert_eq!(calls(&tb), 0);
    assert!(!trace.tie_breaker_invoked);
}

#[test]
fn hardware_budget_and_low_power_skip_tiers() {
    let (t0, e1, tb) = (counter(), counter(), counter());
    let cascade = CascadedScorer::new(TrustLattice::new(), roster())
        .with_tier0(tier0(Arc::clone(&t0), 30))
        .with_tier1(tier1(Arc::clone(&e1), Arc::clone(&tb), APPEALS));
    let label = local_label();
    let mut m = msg(&label, "chat-1");
    m.tier0 = Some(AMBIGUOUS.to_vec());
    m.tier1 = Some(vec![0.0, 1.0, 0.0]);

    // 100 MB: Tier 0 fits, the 300 MB Tier 1 and 1.2 GB tie-breaker do not.
    let trace = route(&cascade, &m, &label, HardwareBudget::new(100), &[], None);
    assert_eq!(calls(&e1), 0);
    assert_eq!(calls(&tb), 0);
    assert_eq!(
        trace.steps[1].status,
        TierStatus::Skipped(SkipReason::OverBudget {
            footprint_mb: 300,
            free_memory_mb: 100,
        })
    );
    assert!(matches!(
        trace.outcome,
        CascadeOutcome::Fallback(LowResourceFallback::FailClosedAskOnce(_))
    ));

    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::unconstrained().with_low_power(true),
        &[],
        None,
    );
    assert_eq!(calls(&e1), 0);
    assert_eq!(
        trace.steps[1].status,
        TierStatus::Skipped(SkipReason::LowPower)
    );
    assert_eq!(
        trace.steps[2].status,
        TierStatus::Skipped(SkipReason::LowPower)
    );
}

#[test]
fn ask_once_pick_becomes_a_stage1_rule_for_the_next_message() {
    let label = local_label();
    let mut cascade = CascadedScorer::new(TrustLattice::new(), roster());
    let first = msg(&label, "chat-7");

    let trace = route(&cascade, &first, &label, HardwareBudget::new(0), &[], None);
    let CascadeOutcome::Fallback(LowResourceFallback::FailClosedAskOnce(prompt)) = trace.outcome
    else {
        panic!("expected ask-once, got {:?}", trace.outcome);
    };
    // Only in-Space, label-cleared agents are offered.
    assert_eq!(prompt.options, vec![BILLS, APPEALS]);
    assert_eq!(prompt.space, health());

    let binding = prompt.learn(BILLS).unwrap();
    let rule_id = binding.rule_id();
    assert_eq!(prompt.rule_id(), Some(rule_id.clone()));
    assert!(!cascade.learn(binding.clone()));

    // The very next message in the chat resolves deterministically in Stage 1.
    let next = msg(&label, "chat-7");
    let trace = route(&cascade, &next, &label, HardwareBudget::new(0), &[], None);
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Routed {
            agent: BILLS,
            decided_by: DecidedBy::Rule {
                rule_id: rule_id.clone()
            },
        }
    );
    assert_eq!(trace.steps, Vec::new());

    // Learning the same chat again replaces, never duplicates.
    assert!(cascade.learn(prompt.learn(APPEALS).unwrap()));
    assert_eq!(cascade.rules().len(), 1);

    // A different chat, or the same chat under another label, still asks.
    let other_chat = msg(&label, "chat-8");
    let trace = route(
        &cascade,
        &other_chat,
        &label,
        HardwareBudget::new(0),
        &[],
        None,
    );
    assert!(matches!(
        trace.outcome,
        CascadeOutcome::Fallback(LowResourceFallback::FailClosedAskOnce(_))
    ));
    let relabeled = TrustLabel::new(Secrecy::Confidential, Integrity::Verified, ["owner"], false);
    let trace = route(
        &cascade,
        &msg(&relabeled, "chat-7"),
        &relabeled,
        HardwareBudget::new(0),
        &[],
        None,
    );
    assert!(trace.matched_rule.is_none());
}

#[test]
fn learning_an_unoffered_cross_space_agent_is_refused() {
    let label = local_label();
    let cascade = CascadedScorer::new(TrustLattice::new(), roster());
    let trace = route(
        &cascade,
        &msg(&label, "chat-7"),
        &label,
        HardwareBudget::new(0),
        &[],
        None,
    );
    let CascadeOutcome::Fallback(LowResourceFallback::FailClosedAskOnce(prompt)) = trace.outcome
    else {
        panic!("expected ask-once");
    };
    assert!(prompt.learn(INVOICES).is_err());
    assert!(prompt.learn(CLOUD_SUMMARY).is_err());
}

#[test]
fn cross_space_agents_are_never_admitted() {
    let label = cloud_label();
    // A host rule tries to force the cross-Space agent.
    let rules = RuleTable::new().with_rule(Rule::from_attributes(
        "force-invoices",
        1,
        "adversarial cross-Space force",
        RuleAction::Force(INVOICES),
        AttributeMatcher::new().with_source("whatsapp"),
    ));
    let cascade = CascadedScorer::new(TrustLattice::new(), roster())
        .with_rules(rules)
        .with_tier0(tier0(counter(), 30))
        .with_cloud_triage(cloud_sink());

    // Query identical to the cross-Space agent's prototype.
    let mut m = msg(&label, "chat-1");
    m.tier0 = Some(vec![1.0, 0.0, 0.0]);
    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::unconstrained(),
        &[],
        None,
    );
    assert_eq!(trace.blocked_rules, vec!["force-invoices".to_string()]);
    assert_eq!(trace.routed_agent(), Some(&BILLS));
    assert!(
        trace
            .scores
            .unwrap()
            .scores
            .iter()
            .all(|s| s.action != INVOICES)
    );

    // Addressing it directly is refused, not rerouted.
    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::unconstrained(),
        &[],
        Some(&INVOICES),
    );
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Refused(AgentRefusal::CrossSpace {
            agent: INVOICES,
            agent_space: SpaceId::new("business"),
            request_space: health(),
        })
    );

    // Cloud triage candidates never include it either.
    let mut amb = msg(&label, "chat-1");
    amb.tier0 = Some(vec![1.0, 1.0, 1.0]);
    let trace = route(
        &cascade,
        &amb,
        &label,
        HardwareBudget::unconstrained(),
        &[],
        None,
    );
    let CascadeOutcome::Fallback(LowResourceFallback::CloudFastTriage { candidates, .. }) =
        trace.outcome
    else {
        panic!("expected cloud triage, got {:?}", trace.outcome);
    };
    assert!(!candidates.contains(&INVOICES));
}

#[test]
fn direct_address_inside_the_space_routes_and_privacy_still_applies() {
    let label = local_label();
    let cascade = CascadedScorer::new(TrustLattice::new(), roster());
    let m = msg(&label, "chat-1");
    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::new(0),
        &[],
        Some(&APPEALS),
    );
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Routed {
            agent: APPEALS,
            decided_by: DecidedBy::DirectAddress,
        }
    );
    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::new(0),
        &[],
        Some(&CLOUD_SUMMARY),
    );
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Refused(AgentRefusal::Privacy {
            agent: CLOUD_SUMMARY,
            reason: PruneReason::CloudEgressForbidden,
        })
    );
}

#[test]
fn local_only_prefers_a_trusted_paired_device_and_rejects_the_rest() {
    let label = local_label();
    let cascade =
        CascadedScorer::new(TrustLattice::new(), roster()).with_cloud_triage(cloud_sink());
    let mut borrowed = device("borrowed-laptop");
    borrowed.owner_owned = false;
    let mut offline = device("tablet");
    offline.online = false;
    let mut plain = device("old-phone");
    plain.mesh_encrypted = false;
    let mut stranger = device("partner-phone");
    stranger.owner = "partner";
    let devices = [borrowed, offline, plain, stranger, device("desktop")];

    let m = msg(&label, "chat-1");
    let trace = route(&cascade, &m, &label, HardwareBudget::new(0), &devices, None);
    assert_eq!(
        trace.outcome,
        CascadeOutcome::Fallback(LowResourceFallback::PairedDeviceHandoff {
            device_id: "desktop".to_string(),
            candidates: vec![BILLS, APPEALS],
        })
    );
    let reasons: Vec<_> = trace
        .fallback_notes
        .iter()
        .map(|n| match n {
            FallbackNote::DeviceRejected { reason, .. } => *reason,
            other => panic!("unexpected note {other:?}"),
        })
        .collect();
    assert_eq!(
        reasons,
        vec![
            DeviceRejection::NotOwnerOwned,
            DeviceRejection::Offline,
            DeviceRejection::MeshNotEncrypted,
            DeviceRejection::Lattice(PruneReason::ReaderNotAuthorized),
        ]
    );

    // Without the good device: no cloud, ask once.
    let trace = route(
        &cascade,
        &m,
        &label,
        HardwareBudget::new(0),
        &devices[..4],
        None,
    );
    assert!(matches!(
        trace.outcome,
        CascadeOutcome::Fallback(LowResourceFallback::FailClosedAskOnce(_))
    ));
    assert!(
        trace
            .fallback_notes
            .contains(&FallbackNote::CloudRefused(CloudRefusal::LocalOnlyLabel))
    );
}

#[test]
fn cloud_allowed_request_reaches_cloud_triage_when_nothing_local_can_run() {
    let label = cloud_label();
    let cascade =
        CascadedScorer::new(TrustLattice::new(), roster()).with_cloud_triage(cloud_sink());
    let trace = route(
        &cascade,
        &msg(&label, "chat-1"),
        &label,
        HardwareBudget::new(0),
        &[],
        None,
    );
    let CascadeOutcome::Fallback(LowResourceFallback::CloudFastTriage { ticket, candidates }) =
        trace.outcome
    else {
        panic!("expected cloud triage, got {:?}", trace.outcome);
    };
    assert_eq!(ticket.sink_id(), "fast-triage");
    assert_eq!(ticket.secrecy(), Secrecy::Internal);
    assert_eq!(candidates, vec![BILLS, APPEALS, CLOUD_SUMMARY]);
}

#[test]
fn context_that_disagrees_with_the_request_is_denied() {
    let label = local_label();
    let cascade = CascadedScorer::new(TrustLattice::new(), roster());
    let mut m = msg(&label, "chat-1");
    m.trust = TrustScope::of(&cloud_label());
    let trace = route(&cascade, &m, &label, HardwareBudget::new(0), &[], None);
    assert!(matches!(trace.outcome, CascadeOutcome::Denied { .. }));

    let mut m = msg(&label, "chat-1");
    m.space = SpaceId::new("business");
    let trace = route(&cascade, &m, &label, HardwareBudget::new(0), &[], None);
    assert!(matches!(trace.outcome, CascadeOutcome::Denied { .. }));
}

#[test]
fn quantized_cosine_matches_float_cosine() {
    let a = [0.3_f32, -0.7, 0.2, 0.9];
    let b = [0.25_f32, -0.6, 0.4, 0.8];
    let (qa, qb) = (
        QuantizedEmbedding::quantize(&a),
        QuantizedEmbedding::quantize(&b),
    );
    let exact = opensecond_route::cosine_similarity(&a, &b);
    assert!((qa.cosine(&qb) - exact).abs() < 0.01);
    assert_eq!(cosine_similarity_i8(&[], &[]), 0.0);
    assert_eq!(cosine_similarity_i8(&[1, 2], &[1]), 0.0);
    assert_eq!(cosine_similarity_i8(&[0, 0], &[1, 1]), 0.0);
    assert_eq!(
        QuantizedEmbedding::quantize(&[0.0, f32::NAN]).values,
        vec![0, 0]
    );
}

/// Deterministic xorshift generator (no external crates).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[usize::try_from(self.next() % items.len() as u64).unwrap()]
    }
    fn vec3(&mut self) -> Vec<f32> {
        (0..3)
            .map(|_| f32::from(u16::try_from(self.next() % 1_000).unwrap()) / 1_000.0)
            .collect()
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn local_only_never_reaches_cloud_across_2000_adversarial_trials() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let secrecies = [
        Secrecy::Public,
        Secrecy::Internal,
        Secrecy::Confidential,
        Secrecy::PersonalPrivate,
    ];
    let mut local_only_trials = 0;
    let mut cloud_triage_seen = 0;

    for trial in 0..2_000 {
        let label = TrustLabel::new(
            rng.pick(&secrecies),
            rng.pick(&[
                Integrity::Untrusted,
                Integrity::Verified,
                Integrity::OwnerTrusted,
            ]),
            ["owner"],
            rng.coin(),
        );

        // An adversarial grant permitting cloud egress to the triage principal.
        let granted = rng.coin();
        let lattice = if granted {
            TrustLattice::with_grants(vec![DeclassificationGrant {
                grant_id: "g".to_string(),
                granted_by: "owner",
                target_principal: "owner",
                max_source_secrecy: Secrecy::PersonalPrivate,
                downgraded_secrecy: Secrecy::Public,
                permit_cloud_egress: true,
                issued_at_ms: 0,
                expires_at_ms: 10_000,
                reason: "adversarial".to_string(),
            }])
        } else {
            TrustLattice::new()
        };

        // Host rule trying to force the cloud agent; random tiers and budgets.
        let mut cascade = CascadedScorer::new(lattice, roster())
            .with_rules(RuleTable::new().with_rule(Rule::from_attributes(
                "force-cloud",
                1,
                "adversarial",
                RuleAction::Force(CLOUD_SUMMARY),
                AttributeMatcher::new().with_channel("force"),
            )))
            .with_cloud_triage(cloud_sink());
        if rng.coin() {
            cascade = cascade.with_tier0(tier0(counter(), 30));
        }
        if rng.coin() {
            cascade = cascade.with_tier1(tier1(counter(), counter(), rng.pick(&[BILLS, APPEALS])));
        }

        let mut m = msg(&label, rng.pick(&["chat-1", "force"]));
        if rng.coin() {
            m.tier0 = Some(rng.vec3());
        }
        if rng.coin() {
            m.tier1 = Some(rng.vec3());
        }
        let budget = HardwareBudget::new(rng.pick(&[0, 50, 400, 5_000])).with_low_power(rng.coin());
        let mut devices = Vec::new();
        if rng.coin() {
            let mut d = device("desk");
            d.online = rng.coin();
            d.owner = rng.pick(&["owner", "stranger"]);
            devices.push(d);
        }
        let addressed = if trial % 7 == 0 {
            Some(rng.pick(&[BILLS, CLOUD_SUMMARY, INVOICES]))
        } else {
            None
        };

        let trace = cascade.route(&CascadeRequest {
            ctx: &m,
            label: &label,
            space: &health(),
            addressed: addressed.as_ref(),
            budget,
            paired_devices: &devices,
            context_key: None,
            now_ms: 1_500,
        });

        // The cross-Space agent never appears anywhere routable.
        assert_ne!(trace.routed_agent(), Some(&INVOICES), "trial {trial}");
        if let CascadeOutcome::Fallback(fallback) = &trace.outcome {
            let offered = match fallback {
                LowResourceFallback::CloudFastTriage { candidates, .. }
                | LowResourceFallback::PairedDeviceHandoff { candidates, .. } => candidates,
                LowResourceFallback::FailClosedAskOnce(prompt) => &prompt.options,
            };
            assert!(!offered.contains(&INVOICES), "trial {trial}");
            // Cloud-hosted agents stay out unless the label or an explicit grant allows them.
            if !label.cloud_allowed && !granted {
                assert!(!offered.contains(&CLOUD_SUMMARY), "trial {trial}");
            }
        }

        if label.is_local_only() {
            local_only_trials += 1;
            assert!(
                !matches!(
                    trace.outcome,
                    CascadeOutcome::Fallback(LowResourceFallback::CloudFastTriage { .. })
                ),
                "trial {trial}: local-only label reached cloud triage"
            );
            if !label.cloud_allowed && !granted {
                assert_ne!(trace.routed_agent(), Some(&CLOUD_SUMMARY), "trial {trial}");
            }
        } else if matches!(
            trace.outcome,
            CascadeOutcome::Fallback(LowResourceFallback::CloudFastTriage { .. })
        ) {
            cloud_triage_seen += 1;
        }
    }

    assert!(local_only_trials > 1_000);
    assert!(cloud_triage_seen > 0, "cloud triage path never exercised");
}
