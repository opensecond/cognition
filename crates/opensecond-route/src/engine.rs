//! Orchestrator combining Stages 0 through 4 into a single auditable [`DecisionEngine`].
//!
//! Pipeline execution order:
//! 1. **Stage 0 ([`TrustLattice`]):** mints the sole [`Admissible<A>`] token. Empty set fails
//!    closed with [`RouteOutcome::Denied`].
//! 2. **Stage 1 ([`RuleTable`]):** evaluates deterministic overrides, exclusions, and boosts
//!    strictly inside `Admissible<A>`. Forced matches short-circuit immediately without running
//!    Stage 2 or Stage 3.
//! 3. **Stage 2 ([`SemanticScorer`]):** scores only the remaining admissible actions; applies
//!    Stage 1 boosts and Stage 4 privacy-monotone bandit shifts in log-probability space.
//! 4. **Stage 3 ([`SplitConformalGate`]):** commits on a safe singleton `|C_alpha| == 1`, or
//!    fails safe with [`RouteOutcome::Abstain`].
//! 5. **Stage 4 ([`BanditCalibrator`]):** updated explicitly via
//!    [`DecisionEngine::observe_feedback`]; can never mutate Stage 0.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::calibrator::{BanditCalibrator, CalibrationUpdate, FeedbackEvent};
use crate::conformal::{AbstainReason, ConformalVerdict, SplitConformalGate};
use crate::lattice::{
    Admissible, Candidate, DeclassificationRecord, PrunedCandidate, TrustLabel, TrustLattice,
};
use crate::rules::{RuleMatch, RuleTable};
use crate::scorer::{ActionScore, ScoreDistribution, ScorerUncertainty, SemanticScorer};

/// Stage that finalized a routing decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionPath {
    /// Zero destinations survived Stage 0 DIFC privacy filtering.
    PrivacyDenied,
    /// Stage 1 deterministic rule matched an admissible destination (or excluded all remaining).
    DeterministicRule,
    /// Stage 2 + Stage 3 produced a safe singleton conformal commit.
    ConformalCommit,
    /// Stage 3 abstained safely (empty, ambiguous, saturated, or below quality floor).
    ConformalAbstain,
}

/// Terminal outcome emitted by [`DecisionEngine::decide`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouteOutcome<A> {
    /// Single permitted destination chosen confidently.
    Routed {
        /// Selected destination action (guaranteed admitted by Stage 0).
        action: A,
        /// Stage responsible for the commit.
        path: DecisionPath,
    },
    /// Safe abstention when automatic commitment is unsafe or ambiguous.
    Abstain {
        /// Conformal prediction set `C_alpha(x)`.
        candidates: Vec<A>,
        /// Safe fallback action, populated **only** if it survived Stage 0 and Stage 1.
        safe_fallback: Option<A>,
        /// Why Stage 3 abstained.
        reason: AbstainReason,
    },
    /// Fail-closed denial when zero candidates remained permitted.
    Denied {
        /// Human-readable explanation of why no destination was allowed.
        reason: String,
    },
}

/// Full audit record emitted for every routing call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionTrace<A> {
    /// Final routing outcome.
    pub outcome: RouteOutcome<A>,
    /// Stage that ended execution.
    pub stage_decided: DecisionPath,
    /// Every candidate removed by Stage 0 alongside its lattice violation.
    pub pruned_by_privacy: Vec<PrunedCandidate<A>>,
    /// Any scoped declassification grants exercised in Stage 0.
    pub declassifications_used: Vec<DeclassificationRecord>,
    /// Count of actions remaining after Stage 0 (and Stage 1 exclusions when applicable).
    pub admissible_count: usize,
    /// Winning deterministic rule match, if Stage 1 committed directly.
    pub matched_rule: Option<RuleMatch<A>>,
    /// Stage 1 rules that attempted to force a destination blocked by Stage 0.
    pub blocked_rules: Vec<String>,
    /// Stage 2 score distribution (adjusted by boosts/bandits when non-zero), if Stage 2 ran.
    pub scores: Option<ScoreDistribution<A>>,
    /// Conformal prediction set `C_alpha(x)` produced by Stage 3.
    pub conformal_set: Vec<A>,
    /// Whether a [`CascadeScorer`](crate::CascadeScorer) escalated to Stage 2b.
    pub escalated_to_deep_scorer: bool,
}

/// Caller-supplied input bundle for a single clock-free routing decision.
#[derive(Clone, Debug)]
pub struct RouteRequest<'a, Ctx, A, P: Ord = String> {
    /// Domain-specific event context exposed to rules and scorers.
    pub ctx: &'a Ctx,
    /// Stage 0 DIFC security label attached to the event.
    pub label: &'a TrustLabel<P>,
    /// Candidate destinations paired with their sink clearances.
    pub candidates: Vec<Candidate<A, P>>,
    /// Optional safe fallback to emit on abstention (included only if admitted).
    pub safe_fallback: Option<A>,
    /// Optional context key for Stage 4 contextual bandit adjustment.
    pub context_key: Option<&'a str>,
    /// Caller-supplied timestamp in milliseconds (zero ambient clock).
    pub now_ms: i64,
}

/// Generic 5-stage decision engine orchestrating Stages 0 through 4.
pub struct DecisionEngine<Ctx, A, S = Box<dyn SemanticScorer<Ctx, A>>, P = String>
where
    A: Clone + Ord,
    P: Ord,
    S: SemanticScorer<Ctx, A>,
{
    lattice: TrustLattice<P>,
    rules: RuleTable<Ctx, A>,
    scorer: S,
    conformal: SplitConformalGate,
    calibrator: BanditCalibrator<A>,
}

impl<Ctx, A, S, P> fmt::Debug for DecisionEngine<Ctx, A, S, P>
where
    A: Clone + Ord + fmt::Debug,
    P: Ord + fmt::Debug,
    S: SemanticScorer<Ctx, A> + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecisionEngine")
            .field("lattice", &self.lattice)
            .field("rules", &self.rules)
            .field("scorer", &self.scorer)
            .field("conformal", &self.conformal)
            .field("calibrator", &self.calibrator)
            .finish()
    }
}

impl<Ctx, A, S, P> DecisionEngine<Ctx, A, S, P>
where
    A: Clone + Ord,
    P: Ord + Clone,
    S: SemanticScorer<Ctx, A>,
{
    /// Assembles a [`DecisionEngine`] from its five stage components.
    pub fn new(
        lattice: TrustLattice<P>,
        rules: RuleTable<Ctx, A>,
        scorer: S,
        conformal: SplitConformalGate,
        calibrator: BanditCalibrator<A>,
    ) -> Self {
        Self {
            lattice,
            rules,
            scorer,
            conformal,
            calibrator,
        }
    }

    /// Read-only reference to the Stage 0 [`TrustLattice`].
    pub fn lattice(&self) -> &TrustLattice<P> {
        &self.lattice
    }

    /// Read-only reference to the Stage 1 [`RuleTable`].
    pub fn rules(&self) -> &RuleTable<Ctx, A> {
        &self.rules
    }

    /// Mutable reference to the Stage 1 [`RuleTable`] (for example, to accept a promoted rule).
    pub fn rules_mut(&mut self) -> &mut RuleTable<Ctx, A> {
        &mut self.rules
    }

    /// Read-only reference to the Stage 2 [`SemanticScorer`].
    pub fn scorer(&self) -> &S {
        &self.scorer
    }

    /// Read-only reference to the Stage 3 [`SplitConformalGate`].
    pub fn conformal(&self) -> &SplitConformalGate {
        &self.conformal
    }

    /// Read-only reference to the Stage 4 [`BanditCalibrator`].
    pub fn calibrator(&self) -> &BanditCalibrator<A> {
        &self.calibrator
    }

    /// Mutable reference to the Stage 4 [`BanditCalibrator`].
    pub fn calibrator_mut(&mut self) -> &mut BanditCalibrator<A> {
        &mut self.calibrator
    }

    /// Feeds one outcome back into Stage 4 calibration (never modifies Stage 0).
    pub fn observe_feedback(&mut self, event: &FeedbackEvent<A>) -> CalibrationUpdate<A> {
        self.calibrator.observe(event)
    }

    /// Executes Stages 0 -> 1 -> 2 -> 3 and returns an auditable [`DecisionTrace`].
    pub fn decide(&self, req: &RouteRequest<'_, Ctx, A, P>) -> DecisionTrace<A> {
        // Stage 0: Unbypassable DIFC lattice filter -> private Admissible<A> proof token.
        let admissible = self
            .lattice
            .admit(req.label, req.candidates.clone(), req.now_ms);
        let pruned_by_privacy = admissible.pruned().to_vec();
        let declassifications_used = admissible.declassifications().to_vec();

        if admissible.is_empty() {
            return denied_trace(
                "zero candidates satisfied Stage 0 trust lattice",
                DecisionPath::PrivacyDenied,
                pruned_by_privacy,
                declassifications_used,
                Vec::new(),
            );
        }

        // Stage 1: Deterministic rules evaluated strictly within Admissible<A>.
        let rule_eval = self.rules.evaluate(req.ctx, &admissible);
        if let Some(matched) = rule_eval.forced {
            let chosen = matched.action.clone();
            return DecisionTrace {
                outcome: RouteOutcome::Routed {
                    action: chosen,
                    path: DecisionPath::DeterministicRule,
                },
                stage_decided: DecisionPath::DeterministicRule,
                pruned_by_privacy,
                declassifications_used,
                admissible_count: admissible.len(),
                matched_rule: Some(matched),
                blocked_rules: rule_eval.blocked_forced_rules,
                scores: None,
                conformal_set: Vec::new(),
                escalated_to_deep_scorer: false,
            };
        }

        let active = if rule_eval.excluded.is_empty() {
            admissible
        } else {
            admissible.retain_subset(|action| !rule_eval.excluded.contains(action))
        };

        if active.is_empty() {
            return denied_trace(
                "all admissible candidates were excluded by Stage 1 rules",
                DecisionPath::DeterministicRule,
                pruned_by_privacy,
                declassifications_used,
                rule_eval.blocked_forced_rules,
            );
        }

        // Stage 2: Semantic scorer + Stage 1 boosts + Stage 4 privacy-monotone shifts.
        let scored = self.scorer.score(req.ctx, &active);
        let escalated_to_deep_scorer = scored.escalated_to_deep;
        let final_dist = apply_shifts(
            &active,
            scored,
            &rule_eval.boosts,
            &self.calibrator,
            req.context_key,
        );

        // Stage 3: Split-conformal selective abstention gate.
        let (outcome, stage_decided, conformal_set) = finalize_conformal(
            self.conformal.evaluate(&final_dist),
            &active,
            req.safe_fallback.as_ref(),
        );

        DecisionTrace {
            outcome,
            stage_decided,
            pruned_by_privacy,
            declassifications_used,
            admissible_count: active.len(),
            matched_rule: None,
            blocked_rules: rule_eval.blocked_forced_rules,
            scores: Some(final_dist),
            conformal_set,
            escalated_to_deep_scorer,
        }
    }
}

fn denied_trace<A>(
    reason: &str,
    stage_decided: DecisionPath,
    pruned_by_privacy: Vec<PrunedCandidate<A>>,
    declassifications_used: Vec<DeclassificationRecord>,
    blocked_rules: Vec<String>,
) -> DecisionTrace<A> {
    DecisionTrace {
        outcome: RouteOutcome::Denied {
            reason: reason.to_string(),
        },
        stage_decided,
        pruned_by_privacy,
        declassifications_used,
        admissible_count: 0,
        matched_rule: None,
        blocked_rules,
        scores: None,
        conformal_set: Vec::new(),
        escalated_to_deep_scorer: false,
    }
}

fn finalize_conformal<A: Clone + PartialEq>(
    verdict: ConformalVerdict<A>,
    active: &Admissible<A>,
    requested_fallback: Option<&A>,
) -> (RouteOutcome<A>, DecisionPath, Vec<A>) {
    match verdict {
        ConformalVerdict::Commit(action) => {
            let set = vec![action.clone()];
            (
                RouteOutcome::Routed {
                    action,
                    path: DecisionPath::ConformalCommit,
                },
                DecisionPath::ConformalCommit,
                set,
            )
        }
        ConformalVerdict::Abstain {
            prediction_set,
            reason,
        } => {
            let safe_fallback = requested_fallback
                .filter(|fallback| active.contains(fallback))
                .cloned();
            (
                RouteOutcome::Abstain {
                    candidates: prediction_set.clone(),
                    safe_fallback,
                    reason,
                },
                DecisionPath::ConformalAbstain,
                prediction_set,
            )
        }
    }
}

pub(crate) fn apply_shifts<A>(
    active: &Admissible<A>,
    scored: ScoreDistribution<A>,
    boosts: &[(A, f64)],
    calibrator: &BanditCalibrator<A>,
    context_key: Option<&str>,
) -> ScoreDistribution<A>
where
    A: Clone + Ord,
{
    let mut boost_map: BTreeMap<&A, f64> = BTreeMap::new();
    for (action, delta) in boosts {
        if active.contains(action) && delta.is_finite() {
            *boost_map.entry(action).or_insert(0.0) += *delta;
        }
    }

    // Defense-in-depth: strip any action a buggy custom scorer returned outside `active`.
    let sanitized_all_valid = scored.scores.len() == active.len()
        && scored
            .scores
            .iter()
            .all(|entry| active.contains(&entry.action));

    let filtered_scores: Vec<ActionScore<A>> = if sanitized_all_valid {
        scored.scores
    } else {
        active
            .iter()
            .map(|action| {
                scored
                    .scores
                    .iter()
                    .find(|entry| &entry.action == action)
                    .cloned()
                    .unwrap_or(ActionScore {
                        action: action.clone(),
                        raw_score: 0.0,
                        probability: 0.0,
                    })
            })
            .collect()
    };

    let shifts: Vec<f64> = filtered_scores
        .iter()
        .map(|entry| {
            let b = boost_map.get(&entry.action).copied().unwrap_or(0.0);
            let c = calibrator.log_odds_shift(active, context_key, &entry.action);
            b + c
        })
        .collect();

    let any_shift = shifts.iter().any(|s| s.abs() > 1e-12);
    if !any_shift && sanitized_all_valid {
        return ScoreDistribution {
            scores: filtered_scores,
            uncertainty: scored.uncertainty,
            stage_tag: scored.stage_tag,
            escalated_to_deep: scored.escalated_to_deep,
        };
    }

    // Adjust in log-probability space and re-softmax while keeping original raw_score values.
    let logits: Vec<f64> = filtered_scores
        .iter()
        .zip(&shifts)
        .map(|(entry, shift)| entry.probability.max(1e-12).ln() + shift)
        .collect();
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| (l - max_logit).exp()).collect();
    let sum: f64 = exps.iter().sum();

    let mut adjusted: Vec<ActionScore<A>> = filtered_scores
        .into_iter()
        .zip(exps)
        .map(|(entry, e)| {
            let probability = if sum > 0.0 && sum.is_finite() {
                e / sum
            } else {
                0.0
            };
            ActionScore {
                action: entry.action,
                raw_score: entry.raw_score,
                probability,
            }
        })
        .collect();

    adjusted.sort_by(|a, b| {
        b.probability
            .partial_cmp(&a.probability)
            .unwrap_or(Ordering::Equal)
    });

    let top2_margin = match adjusted.as_slice() {
        [] => 0.0,
        [_] => 1.0,
        [first, second, ..] => (first.probability - second.probability).max(0.0),
    };

    ScoreDistribution {
        scores: adjusted,
        uncertainty: ScorerUncertainty {
            top2_margin,
            forced_syntax_fraction: scored.uncertainty.forced_syntax_fraction,
            calibrated: scored.uncertainty.calibrated,
        },
        stage_tag: scored.stage_tag,
        escalated_to_deep: scored.escalated_to_deep,
    }
}
