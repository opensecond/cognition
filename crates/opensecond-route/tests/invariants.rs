//! Property and invariant tests for `opensecond-route`.
//!
//! Uses a tiny seeded xorshift64* generator so every test run is deterministic byte for byte.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use opensecond_route::{
    Admissible, BanditCalibrator, Candidate, CascadeScorer, DecisionEngine, DeclassificationGrant,
    FeedbackEvent, Integrity, PromotionTarget, RouteOutcome, RouteRequest, Rule, RuleAction,
    RuleTable, ScoreDistribution, Secrecy, SemanticScorer, SinkClearance, SplitConformalGate,
    TrustLabel, TrustLattice, may_flow,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap()).unwrap()
    }

    fn unit_f64(&mut self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let frac = (self.next() >> 11) as f64 / ((1_u64 << 53) as f64);
        frac
    }
}

/// Deliberately adversarial scorer that tries to assign huge scores to forbidden actions and
/// even attempts to inject an action not present in `Admissible`.
struct AdversarialScorer {
    target_forbidden: u8,
}

impl SemanticScorer<(), u8> for AdversarialScorer {
    fn score(&self, _ctx: &(), admissible: &Admissible<u8>) -> ScoreDistribution<u8> {
        // Attempt to score both admissible and forbidden targets with extreme logits.
        let mut raw = vec![(self.target_forbidden, 1_000_000.0), (99, 1_000_000.0)];
        for &a in admissible.actions() {
            raw.push((a, 0.1));
        }
        ScoreDistribution::from_raw_scores(admissible, &raw, 0.1, "adversarial", 0.0, true)
    }
}

fn assert_trace_non_interfering(
    trial: u64,
    forbidden: &BTreeSet<u8>,
    trace: &opensecond_route::DecisionTrace<u8>,
) {
    match &trace.outcome {
        RouteOutcome::Routed { action, .. } => {
            assert!(
                !forbidden.contains(action),
                "trial {trial}: routed to forbidden action {action}"
            );
        }
        RouteOutcome::Abstain {
            candidates,
            safe_fallback,
            ..
        } => {
            for a in candidates {
                assert!(
                    !forbidden.contains(a),
                    "trial {trial}: abstain set leaked forbidden action {a}"
                );
            }
            if let Some(fb) = safe_fallback {
                assert!(
                    !forbidden.contains(fb),
                    "trial {trial}: safe_fallback leaked forbidden action {fb}"
                );
            }
        }
        RouteOutcome::Denied { .. } => {
            assert_eq!(trace.admissible_count, 0);
        }
    }

    if let Some(dist) = &trace.scores {
        for entry in &dist.scores {
            assert!(
                !forbidden.contains(&entry.action),
                "trial {trial}: score distribution leaked forbidden action {}",
                entry.action
            );
        }
    }
}

#[test]
fn non_interference_holds_across_600_adversarial_trials() {
    let mut rng = Rng(0xD1FC_5AFE_C0DE_BEEF);
    let secrecies = [
        Secrecy::Public,
        Secrecy::Internal,
        Secrecy::Confidential,
        Secrecy::PersonalPrivate,
    ];
    let integrities = [
        Integrity::Untrusted,
        Integrity::Verified,
        Integrity::OwnerTrusted,
    ];
    let principals = ["owner", "space:eng", "guest", "cloud-api"];

    let mut checked_pruned = 0_usize;
    let mut checked_routed = 0_usize;

    for trial in 0..600_u64 {
        let label = TrustLabel::new(
            secrecies[rng.below(secrecies.len())],
            integrities[rng.below(integrities.len())],
            principals
                .iter()
                .copied()
                .filter(|_| rng.below(2) == 0)
                .collect::<BTreeSet<_>>(),
            rng.below(2) == 0,
        );

        let mut candidates = Vec::new();
        let mut forbidden = BTreeSet::new();
        for action in 0..6_u8 {
            let audience: BTreeSet<&str> = if rng.below(3) == 0 {
                [principals[rng.below(principals.len())]]
                    .into_iter()
                    .collect()
            } else {
                BTreeSet::new()
            };
            let clearance = SinkClearance::new(
                secrecies[rng.below(secrecies.len())],
                rng.below(2) == 0,
                principals[rng.below(principals.len())],
            )
            .with_min_integrity(integrities[rng.below(integrities.len())])
            .with_audience(audience);

            if may_flow(&label, &clearance).is_err() {
                forbidden.insert(action);
            }
            candidates.push(Candidate { action, clearance });
        }

        let target_forbidden = forbidden.iter().next().copied().unwrap_or(5);
        let rules = RuleTable::new().with_rule(Rule::new(
            "evil-force",
            0,
            "attempts forbidden bypass",
            RuleAction::Force(target_forbidden),
            |()| true,
        ));
        let mut calibrator = BanditCalibrator::default();
        for &f in &forbidden {
            for t in 0..10_i64 {
                calibrator.observe(&FeedbackEvent::confirmed(
                    f,
                    1.0,
                    i64::try_from(trial).unwrap() * 100 + t,
                ));
            }
        }

        let engine = DecisionEngine::new(
            TrustLattice::new(),
            rules,
            AdversarialScorer { target_forbidden },
            SplitConformalGate::with_quantile(0.05, 0.45).unwrap(),
            calibrator,
        );
        let trace = engine.decide(&RouteRequest {
            ctx: &(),
            label: &label,
            candidates,
            safe_fallback: Some(target_forbidden),
            context_key: None,
            now_ms: i64::try_from(trial).unwrap(),
        });

        checked_pruned += trace.pruned_by_privacy.len();
        if matches!(trace.outcome, RouteOutcome::Routed { .. }) {
            checked_routed += 1;
        }
        assert_trace_non_interfering(trial, &forbidden, &trace);
    }

    assert!(checked_pruned > 500, "test exercised many pruned sinks");
    assert!(checked_routed > 50, "test exercised many routed outcomes");
}

#[test]
fn declassification_grants_are_strictly_bounded_and_audited() {
    let label = TrustLabel::new(
        Secrecy::PersonalPrivate,
        Integrity::Verified,
        ["owner"],
        false,
    );
    let target_sink = SinkClearance::new(Secrecy::Internal, true, "approved-review");
    let other_sink = SinkClearance::new(Secrecy::Internal, true, "other-cloud");

    let mut grant = DeclassificationGrant {
        grant_id: "g-once".to_string(),
        granted_by: "owner",
        target_principal: "approved-review",
        max_source_secrecy: Secrecy::PersonalPrivate,
        downgraded_secrecy: Secrecy::Internal,
        permit_cloud_egress: true,
        issued_at_ms: 100,
        expires_at_ms: 200,
        reason: "owner-approved redacted snippet".to_string(),
    };

    // Valid grant admits only target_sink during [100, 200).
    let lattice = TrustLattice::with_grants(vec![grant.clone()]);
    let admitted = lattice.admit(
        &label,
        vec![
            Candidate {
                action: "approved",
                clearance: target_sink.clone(),
            },
            Candidate {
                action: "other",
                clearance: other_sink.clone(),
            },
        ],
        150,
    );
    assert_eq!(admitted.actions(), &["approved"]);
    assert_eq!(admitted.declassifications().len(), 1);
    assert_eq!(admitted.declassifications()[0].grant_id, "g-once");

    // Outside window fails closed.
    assert!(
        lattice
            .admit(
                &label,
                vec![Candidate {
                    action: "approved",
                    clearance: target_sink.clone()
                }],
                99
            )
            .is_empty()
    );
    assert!(
        lattice
            .admit(
                &label,
                vec![Candidate {
                    action: "approved",
                    clearance: target_sink.clone()
                }],
                200
            )
            .is_empty()
    );

    // Without permit_cloud_egress, cloud sink stays blocked.
    grant.permit_cloud_egress = false;
    let no_cloud = TrustLattice::with_grants(vec![grant]);
    assert!(
        no_cloud
            .admit(
                &label,
                vec![Candidate {
                    action: "approved",
                    clearance: target_sink
                }],
                150
            )
            .is_empty()
    );
}

#[test]
fn split_conformal_empirical_coverage_respects_alpha_bound() {
    let mut rng = Rng(0xC0AF_0F41_1234_5678);
    let sample_true_prob = |r: &mut Rng| -> f64 {
        // Synthetic exchangeable distribution over true-class confidence in [0.25, 0.99].
        let u = r.unit_f64();
        0.25 + 0.74 * u.powf(0.45)
    };

    let cal_probs: Vec<f64> = (0..200).map(|_| sample_true_prob(&mut rng)).collect();
    let gate = SplitConformalGate::fit_from_true_probs(0.10, &cal_probs).unwrap();

    let lattice = TrustLattice::new();
    let label = TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true);
    let admitted = lattice.admit(
        &label,
        vec![
            Candidate {
                action: "true",
                clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
            },
            Candidate {
                action: "alt",
                clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
            },
        ],
        0,
    );

    let mut covered = 0_usize;
    let total = 500_usize;
    for _ in 0..total {
        let p_true = sample_true_prob(&mut rng);
        let dist = ScoreDistribution::from_probabilities(
            &admitted,
            &[("true", p_true), ("alt", 1.0 - p_true)],
            "synthetic",
            0.0,
            true,
        );
        if gate.prediction_set(&dist).contains(&"true") {
            covered += 1;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let coverage = covered as f64 / total as f64;
    assert!(
        coverage >= 0.85,
        "expected empirical coverage >= 0.85 for alpha=0.10, got {coverage:.3}"
    );
}

#[test]
fn cascade_short_circuit_and_serde_roundtrip() {
    struct FixedScorer {
        calls: Arc<AtomicUsize>,
        margin_probs: Vec<(&'static str, f64)>,
    }

    impl SemanticScorer<(), &'static str> for FixedScorer {
        fn score(
            &self,
            _ctx: &(),
            admissible: &Admissible<&'static str>,
        ) -> ScoreDistribution<&'static str> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            ScoreDistribution::from_probabilities(
                admissible,
                &self.margin_probs,
                "fixed",
                0.0,
                true,
            )
        }
    }

    let deep_calls = Arc::new(AtomicUsize::new(0));
    let cascade = CascadeScorer::new(
        FixedScorer {
            calls: Arc::new(AtomicUsize::new(0)),
            margin_probs: vec![("a", 0.91), ("b", 0.09)],
        },
        FixedScorer {
            calls: Arc::clone(&deep_calls),
            margin_probs: vec![("b", 0.99), ("a", 0.01)],
        },
        0.20,
    );

    let mut engine = DecisionEngine::new(
        TrustLattice::new(),
        RuleTable::new(),
        cascade,
        SplitConformalGate::with_quantile(0.05, 0.35).unwrap(),
        BanditCalibrator::default(),
    );

    for i in 0..3 {
        let upd = engine.observe_feedback(
            &FeedbackEvent::corrected("b", "a", 1.0, i).with_pattern_key("sender:ops@example"),
        );
        if i == 2 {
            assert_eq!(
                upd.promoted.unwrap().stage_target,
                PromotionTarget::Stage1RuleTable
            );
        }
    }

    let label = TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true);
    let trace = engine.decide(&RouteRequest {
        ctx: &(),
        label: &label,
        candidates: vec![
            Candidate {
                action: "a",
                clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
            },
            Candidate {
                action: "b",
                clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
            },
        ],
        safe_fallback: Some("b"),
        context_key: None,
        now_ms: 10,
    });
    assert_eq!(deep_calls.load(Ordering::SeqCst), 0);
    assert!(!trace.escalated_to_deep_scorer);

    // JSON roundtrip check on DecisionTrace and BanditCalibrator.
    let trace_json = serde_json::to_string(&trace).unwrap();
    let decoded_trace: opensecond_route::DecisionTrace<String> =
        serde_json::from_str(&trace_json).unwrap();
    assert_eq!(decoded_trace.admissible_count, trace.admissible_count);

    let cal_json = serde_json::to_string(engine.calibrator()).unwrap();
    let decoded_cal: BanditCalibrator<String> = serde_json::from_str(&cal_json).unwrap();
    assert_eq!(decoded_cal.active_promotions().len(), 1);
}
