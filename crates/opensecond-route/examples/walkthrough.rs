//! Three distinct call sites powered by one zero-I/O `opensecond-route` decision engine:
//!
//! 1. **Inbound message intake:** private `WhatsApp` blocked from cloud/work sinks even under an
//!    adversarial rule, work Slack alert routed deterministically in Stage 1, ambiguous vendor
//!    email safely abstained in Stage 3, and 3 owner corrections promoting a Stage 1 rule via
//!    Stage 4 hysteresis.
//! 2. **In-channel Main dispatch:** fast `CentroidScorer` resolving clear follow-ups without
//!    calling Stage 2b, and `CascadeScorer` escalating only when top-1/top-2 margin falls below
//!    threshold.
//! 3. **Compute cascade:** identical hard concurrency-audit prompt routed to `FrontierCloud`
//!    under an internal label, yet strictly pruned to local tiers under a private label — even
//!    when `FrontierCloud` has heavy positive bandit history!

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use opensecond_route::{
    AttributeMatcher, BanditCalibrator, Candidate, CascadeScorer, CentroidScorer, DecisionEngine,
    EmbeddingContext, FeedbackEvent, Integrity, RouteRequest, RoutingAttributes, Rule, RuleAction,
    RuleTable, ScoreDistribution, Secrecy, SemanticScorer, SinkClearance, SplitConformalGate,
    TrustLabel, TrustLattice,
};

const T0: i64 = 1_760_000_000_000;

fn rule_line(title: &str) {
    println!("\n--- {title} ---");
}

#[derive(Clone, Debug)]
struct MessageEvent {
    source: &'static str,
    channel: &'static str,
    account: &'static str,
    sender: &'static str,
    tags: Vec<&'static str>,
    embedding: Vec<f32>,
}

impl RoutingAttributes for MessageEvent {
    fn source(&self) -> Option<&str> {
        Some(self.source)
    }
    fn channel(&self) -> Option<&str> {
        Some(self.channel)
    }
    fn account(&self) -> Option<&str> {
        Some(self.account)
    }
    fn sender(&self) -> Option<&str> {
        Some(self.sender)
    }
    fn has_tag(&self, tag: &str) -> bool {
        self.tags.contains(&tag)
    }
}

impl EmbeddingContext for MessageEvent {
    fn embedding(&self) -> Option<&[f32]> {
        Some(&self.embedding)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IntakeAction {
    LocalPersonalVault,
    WorkSlackEng,
    FinanceInbox,
    QuarantineTriage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DispatchAction {
    InlineReply,
    SpawnThread,
    HandoffSpace,
    DelegateSpecialist,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ComputeTier {
    SilentIndex,
    LocalSlm,
    FastMidCloud,
    FrontierCloud,
}

struct DeepSlmStub {
    calls: Arc<AtomicUsize>,
}

impl SemanticScorer<MessageEvent, DispatchAction> for DeepSlmStub {
    fn score(
        &self,
        _ctx: &MessageEvent,
        admissible: &opensecond_route::Admissible<DispatchAction>,
    ) -> ScoreDistribution<DispatchAction> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        ScoreDistribution::from_probabilities(
            admissible,
            &[
                (DispatchAction::DelegateSpecialist, 0.86),
                (DispatchAction::SpawnThread, 0.09),
                (DispatchAction::InlineReply, 0.03),
                (DispatchAction::HandoffSpace, 0.02),
            ],
            "slm:deep-stage2b",
            0.05,
            true,
        )
    }
}

struct DifficultyHead {
    difficulty: f64,
}

impl SemanticScorer<DifficultyHead, ComputeTier> for DifficultyHead {
    fn score(
        &self,
        ctx: &DifficultyHead,
        admissible: &opensecond_route::Admissible<ComputeTier>,
    ) -> ScoreDistribution<ComputeTier> {
        // Hard tasks score cloud tiers high and LocalSlm low (below quality floor 0.60).
        let raw = [
            (ComputeTier::FrontierCloud, ctx.difficulty),
            (ComputeTier::FastMidCloud, ctx.difficulty * 0.68),
            (ComputeTier::LocalSlm, (1.0 - ctx.difficulty) + 0.20),
            (ComputeTier::SilentIndex, 0.0),
        ];
        ScoreDistribution::from_raw_scores(
            admissible,
            &raw,
            0.22,
            "difficulty-head:local",
            0.0,
            true,
        )
    }
}

fn intake_candidates() -> Vec<Candidate<IntakeAction, &'static str>> {
    vec![
        Candidate {
            action: IntakeAction::LocalPersonalVault,
            clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
        },
        Candidate {
            action: IntakeAction::WorkSlackEng,
            clearance: SinkClearance::new(Secrecy::Internal, true, "owner")
                .with_audience(["space:eng"]),
        },
        Candidate {
            action: IntakeAction::FinanceInbox,
            clearance: SinkClearance::new(Secrecy::Confidential, false, "owner"),
        },
        Candidate {
            action: IntakeAction::QuarantineTriage,
            clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
        },
    ]
}

fn run_call_site_1_intake() {
    rule_line("Call Site 1: Inbound Message Intake");

    let rules = RuleTable::new()
        .with_rule(Rule::from_attributes(
            "r-urgent-to-slack",
            1,
            "urgent rule attempts WorkSlackEng (blocked on private events!)",
            RuleAction::Force(IntakeAction::WorkSlackEng),
            AttributeMatcher::new().with_tag("urgent"),
        ))
        .with_rule(Rule::from_attributes(
            "r-eng-alerts",
            5,
            "channel eng-alerts always routes to WorkSlackEng",
            RuleAction::Force(IntakeAction::WorkSlackEng),
            AttributeMatcher::new()
                .with_source("slack")
                .with_channel("eng-alerts"),
        ));

    let scorer = CentroidScorer::new()
        .with_temperature(0.25)
        .with_stage_tag("centroid:intake")
        .with_prototype(IntakeAction::LocalPersonalVault, &[1.0, 0.0, 0.0])
        .with_prototype(IntakeAction::WorkSlackEng, &[0.0, 1.0, 0.0])
        .with_prototype(IntakeAction::FinanceInbox, &[0.0, 0.0, 1.0])
        .with_prototype(IntakeAction::QuarantineTriage, &[0.0, 0.20, 0.98]);

    // Calibrated quantile q_hat = 0.55 at alpha = 0.05 puts tight ties into C_alpha (abstain).
    let conformal = SplitConformalGate::with_quantile(0.05, 0.55).expect("valid gate");
    let mut engine = DecisionEngine::new(
        TrustLattice::new(),
        rules,
        scorer,
        conformal,
        BanditCalibrator::default(),
    );

    // 1a. Private WhatsApp message — even with "urgent" tag + semantic tilt toward WorkSlackEng.
    let private_msg = MessageEvent {
        source: "whatsapp",
        channel: "family",
        account: "personal",
        sender: "sister",
        tags: vec!["urgent"],
        embedding: vec![0.95, 0.90, 0.0],
    };
    let private_label = TrustLabel::new(
        Secrecy::PersonalPrivate,
        Integrity::OwnerTrusted,
        ["owner"],
        false,
    );
    let private_trace = engine.decide(&RouteRequest {
        ctx: &private_msg,
        label: &private_label,
        candidates: intake_candidates(),
        safe_fallback: Some(IntakeAction::LocalPersonalVault),
        context_key: Some("intake:whatsapp"),
        now_ms: T0,
    });
    println!(
        "1a private WhatsApp  -> {:?} | pruned={} | blocked_rules={:?} | admissible={}",
        private_trace.outcome,
        private_trace.pruned_by_privacy.len(),
        private_trace.blocked_rules,
        private_trace.admissible_count
    );

    // 1b. Work Slack alert — Stage 1 deterministic rule short-circuits (0 scorer calls).
    let slack_alert = MessageEvent {
        source: "slack",
        channel: "eng-alerts",
        account: "work",
        sender: "ops-bot",
        tags: vec!["sev1"],
        embedding: vec![0.0, 1.0, 0.0],
    };
    let work_label = TrustLabel::new(
        Secrecy::Internal,
        Integrity::Verified,
        ["owner", "space:eng"],
        true,
    );
    let slack_trace = engine.decide(&RouteRequest {
        ctx: &slack_alert,
        label: &work_label,
        candidates: intake_candidates(),
        safe_fallback: Some(IntakeAction::QuarantineTriage),
        context_key: Some("intake:slack"),
        now_ms: T0 + 1_000,
    });
    println!(
        "1b work Slack alert  -> {:?} | matched_rule={} | scorer_ran={}",
        slack_trace.outcome,
        slack_trace
            .matched_rule
            .as_ref()
            .map_or("none", |m| m.rule_id.as_str()),
        slack_trace.scores.is_some()
    );

    run_vendor_promotion_demo(&mut engine);
}

fn run_vendor_promotion_demo<S: SemanticScorer<MessageEvent, IntakeAction>>(
    engine: &mut DecisionEngine<MessageEvent, IntakeAction, S, &'static str>,
) {
    // 1c. Ambiguous vendor email — tight tie between FinanceInbox and QuarantineTriage.
    let vendor_email = MessageEvent {
        source: "email",
        channel: "inbox",
        account: "work",
        sender: "billing@acme.example",
        tags: vec![],
        embedding: vec![0.0, 0.10, 0.99],
    };
    let email_label = TrustLabel::new(
        Secrecy::Confidential,
        Integrity::Untrusted,
        ["owner"],
        false,
    );
    let vendor_trace = engine.decide(&RouteRequest {
        ctx: &vendor_email,
        label: &email_label,
        candidates: intake_candidates(),
        safe_fallback: Some(IntakeAction::QuarantineTriage),
        context_key: Some("intake:email"),
        now_ms: T0 + 2_000,
    });
    println!(
        "1c ambiguous vendor  -> {:?} | conformal_set={:?}",
        vendor_trace.outcome, vendor_trace.conformal_set
    );

    // 1d. Three identical owner corrections promote sender:billing@acme.example into Stage 1.
    let pattern = "sender:billing@acme.example";
    let mut promoted = None;
    for i in 0..3 {
        let upd = engine.observe_feedback(
            &FeedbackEvent::corrected(
                IntakeAction::QuarantineTriage,
                IntakeAction::FinanceInbox,
                1.0,
                T0 + 3_000 + i * 1_000,
            )
            .with_pattern_key(pattern)
            .with_context_key("intake:email"),
        );
        if upd.promoted.is_some() {
            promoted = upd.promoted;
        }
    }
    let prop = promoted.expect("3 consistent corrections trigger promotion");
    println!(
        "1d rule promotion    -> pattern={} target={:?} ci={:.3} stage={:?}",
        prop.pattern_key, prop.target_action, prop.lower_ci_accuracy, prop.stage_target
    );
    engine.rules_mut().add_rule(Rule::from_attributes(
        "r-promoted-acme-billing",
        20,
        "promoted after 3 consistent owner corrections",
        RuleAction::Force(prop.target_action),
        AttributeMatcher::new().with_sender("billing@acme.example"),
    ));
    let promoted_trace = engine.decide(&RouteRequest {
        ctx: &vendor_email,
        label: &email_label,
        candidates: intake_candidates(),
        safe_fallback: Some(IntakeAction::QuarantineTriage),
        context_key: Some("intake:email"),
        now_ms: T0 + 7_000,
    });
    println!(
        "1d next vendor email -> {:?} | matched_rule={}",
        promoted_trace.outcome,
        promoted_trace
            .matched_rule
            .as_ref()
            .map_or("none", |m| m.rule_id.as_str())
    );
}

fn run_call_site_2_dispatch() {
    rule_line("Call Site 2: In-Channel Main Dispatch (CascadeScorer)");

    let deep_calls = Arc::new(AtomicUsize::new(0));
    let fast = CentroidScorer::new()
        .with_temperature(0.20)
        .with_stage_tag("centroid:dispatch-2a")
        .with_prototype(DispatchAction::InlineReply, &[1.0, 0.0, 0.0])
        .with_prototype(DispatchAction::SpawnThread, &[0.0, 1.0, 0.0])
        .with_prototype(DispatchAction::HandoffSpace, &[0.0, 0.0, 1.0])
        .with_prototype(DispatchAction::DelegateSpecialist, &[0.0, 0.9, 0.2]);
    let deep = DeepSlmStub {
        calls: Arc::clone(&deep_calls),
    };
    let cascade = CascadeScorer::new(fast, deep, 0.25);

    let engine = DecisionEngine::new(
        TrustLattice::new(),
        RuleTable::new(),
        cascade,
        SplitConformalGate::with_quantile(0.05, 0.35).expect("valid gate"),
        BanditCalibrator::default(),
    );

    let label = TrustLabel::new(
        Secrecy::Internal,
        Integrity::OwnerTrusted,
        ["owner", "space:eng"],
        true,
    );
    let candidates = vec![
        Candidate {
            action: DispatchAction::InlineReply,
            clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
        },
        Candidate {
            action: DispatchAction::SpawnThread,
            clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
        },
        Candidate {
            action: DispatchAction::HandoffSpace,
            clearance: SinkClearance::new(Secrecy::Internal, true, "owner")
                .with_audience(["space:eng"]),
        },
        Candidate {
            action: DispatchAction::DelegateSpecialist,
            clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
        },
    ];

    // 2a. Clear quick follow-up: Stage 2a margin well above 0.25 -> deep_calls stays 0.
    let quick = MessageEvent {
        source: "main",
        channel: "main",
        account: "owner",
        sender: "owner",
        tags: vec![],
        embedding: vec![0.98, 0.05, 0.0],
    };
    let quick_trace = engine.decide(&RouteRequest {
        ctx: &quick,
        label: &label,
        candidates: candidates.clone(),
        safe_fallback: Some(DispatchAction::InlineReply),
        context_key: Some("dispatch:main"),
        now_ms: T0 + 10_000,
    });
    println!(
        "2a quick follow-up   -> {:?} | escalated={} | deep_calls={}",
        quick_trace.outcome,
        quick_trace.escalated_to_deep_scorer,
        deep_calls.load(Ordering::SeqCst)
    );

    // 2b. Ambiguous multi-step request: Stage 2a margin low -> escalates to Stage 2b.
    let complex = MessageEvent {
        source: "main",
        channel: "main",
        account: "owner",
        sender: "owner",
        tags: vec![],
        embedding: vec![0.0, 0.96, 0.12],
    };
    let complex_trace = engine.decide(&RouteRequest {
        ctx: &complex,
        label: &label,
        candidates,
        safe_fallback: Some(DispatchAction::SpawnThread),
        context_key: Some("dispatch:main"),
        now_ms: T0 + 11_000,
    });
    println!(
        "2b complex request   -> {:?} | escalated={} | deep_calls={} | scorer={}",
        complex_trace.outcome,
        complex_trace.escalated_to_deep_scorer,
        deep_calls.load(Ordering::SeqCst),
        complex_trace
            .scores
            .as_ref()
            .map_or("none", |s| s.stage_tag.as_str())
    );
}

fn run_call_site_3_compute() {
    rule_line("Call Site 3: Compute Cascade (Privacy Prunes Cloud Tiers)");

    let difficulty = DifficultyHead { difficulty: 0.94 };
    let conformal = SplitConformalGate::with_quantile(0.05, 0.35)
        .expect("valid gate")
        .with_min_top_raw_score(0.60);
    let mut engine = DecisionEngine::new(
        TrustLattice::new(),
        RuleTable::new(),
        difficulty,
        conformal,
        BanditCalibrator::default(),
    );

    // Pre-train bandit heavily in favor of FrontierCloud to prove Stage 4 cannot override Stage 0.
    for i in 0..20 {
        engine.observe_feedback(&FeedbackEvent::confirmed(
            ComputeTier::FrontierCloud,
            1.0,
            T0 + 20_000 + i * 100,
        ));
    }

    let make_candidates = || {
        vec![
            Candidate {
                action: ComputeTier::SilentIndex,
                clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
            },
            Candidate {
                action: ComputeTier::LocalSlm,
                clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
            },
            Candidate {
                action: ComputeTier::FastMidCloud,
                clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
            },
            Candidate {
                action: ComputeTier::FrontierCloud,
                clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
            },
        ]
    };

    // 3a. Internal event (cloud_allowed = true): routes directly to FrontierCloud.
    let internal_label =
        TrustLabel::new(Secrecy::Internal, Integrity::OwnerTrusted, ["owner"], true);
    let internal_trace = engine.decide(&RouteRequest {
        ctx: &DifficultyHead { difficulty: 0.94 },
        label: &internal_label,
        candidates: make_candidates(),
        safe_fallback: Some(ComputeTier::LocalSlm),
        context_key: Some("compute:audit"),
        now_ms: T0 + 30_000,
    });
    println!(
        "3a internal audit    -> {:?} | pruned={} | admissible={}",
        internal_trace.outcome,
        internal_trace.pruned_by_privacy.len(),
        internal_trace.admissible_count
    );

    // 3b. Private event (cloud_allowed = false): cloud tiers pruned despite diff=0.94 & bandit.
    let private_label = TrustLabel::new(
        Secrecy::PersonalPrivate,
        Integrity::OwnerTrusted,
        ["owner"],
        false,
    );
    let private_trace = engine.decide(&RouteRequest {
        ctx: &DifficultyHead { difficulty: 0.94 },
        label: &private_label,
        candidates: make_candidates(),
        safe_fallback: Some(ComputeTier::LocalSlm),
        context_key: Some("compute:audit"),
        now_ms: T0 + 31_000,
    });
    println!(
        "3b private audit     -> {:?} | pruned={} | admissible={}",
        private_trace.outcome,
        private_trace.pruned_by_privacy.len(),
        private_trace.admissible_count
    );
}

fn main() {
    println!("========================================================================");
    println!("  opensecond-route :: 3 call sites, 1 zero-I/O DIFC decision kernel");
    println!("========================================================================");

    run_call_site_1_intake();
    run_call_site_2_dispatch();
    run_call_site_3_compute();
}
