//! Stage 4: Privacy-monotone online bandit calibration and hysteresis rule promotion.
//!
//! Human corrections arrive sparsely and carry asymmetric cost (a wrong cross-Space route is far
//! worse than a harmless triage prompt). [`BanditCalibrator`] maintains Beta-Bernoulli posteriors
//! globally per action and optionally per `context_key`, producing bounded log-odds shifts for
//! Stage 2.
//!
//! When repeated identical corrections for the same `pattern_key` exceed the confirmation count
//! and Wilson lower confidence bound, Stage 4 emits a [`RulePromotionProposal`] targeting
//! [`PromotionTarget::Stage1RuleTable`] only — with Schmitt-trigger hysteresis so borderline noise
//! cannot chatter between promoted and demoted states.
//!
//! **Privacy monotonicity invariant:** `BanditCalibrator` holds no reference to [`TrustLattice`](crate::TrustLattice),
//! cannot grant clearances, and [`BanditCalibrator::log_odds_shift`] strictly returns `0.0` for any
//! action outside `&Admissible<A>`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::lattice::Admissible;

/// Beta-Bernoulli posterior tracking successes (`alpha`) and failures (`beta`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BetaPosterior {
    /// Positive pseudo-count (starts at `1.0` uniform prior).
    pub alpha: f64,
    /// Negative pseudo-count (starts at `1.0` uniform prior).
    pub beta: f64,
}

impl Default for BetaPosterior {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
        }
    }
}

impl BetaPosterior {
    /// Posterior mean $\frac{\alpha}{\alpha + \beta}$.
    pub fn mean(self) -> f64 {
        let total = self.alpha + self.beta;
        if total > 0.0 && total.is_finite() {
            self.alpha / total
        } else {
            0.5
        }
    }

    /// Posterior variance $\frac{\alpha\beta}{(\alpha + \beta)^2(\alpha + \beta + 1)}$.
    pub fn variance(self) -> f64 {
        let total = self.alpha + self.beta;
        if total <= 0.0 || !total.is_finite() {
            return 0.25;
        }
        (self.alpha * self.beta) / (total * total * (total + 1.0))
    }

    /// Upper confidence bound `mean + exploration * sqrt(variance)`.
    pub fn ucb(self, exploration: f64) -> f64 {
        let bonus = if exploration.is_finite() {
            exploration.max(0.0) * self.variance().max(0.0).sqrt()
        } else {
            0.0
        };
        (self.mean() + bonus).clamp(0.0, 1.0)
    }

    /// Updates the posterior with multiplicative forgetting and a weighted observation.
    pub fn update(&mut self, positive: bool, weight: f64, decay: f64) {
        let factor = if decay.is_finite() {
            decay.clamp(0.5, 1.0)
        } else {
            1.0
        };
        // Keep the Beta(1, 1) prior anchored while decaying accumulated evidence.
        self.alpha = 1.0 + (self.alpha - 1.0) * factor;
        self.beta = 1.0 + (self.beta - 1.0) * factor;
        let w = if weight.is_finite() {
            weight.clamp(0.0, 10.0)
        } else {
            0.0
        };
        if positive {
            self.alpha += w;
        } else {
            self.beta += w;
        }
    }

    /// Returns `true` if zero observations have been recorded beyond the `Beta(1, 1)` prior.
    pub fn is_cold(self) -> bool {
        (self.alpha - 1.0).abs() < 1e-12 && (self.beta - 1.0).abs() < 1e-12
    }
}

/// Wilson score lower confidence bound for `successes` out of `trials` at z-score `z`.
pub fn wilson_lower_bound(successes: u32, trials: u32, z: f64) -> f64 {
    if trials == 0 || !z.is_finite() || z < 0.0 {
        return 0.0;
    }
    let n = f64::from(trials);
    let p = (f64::from(successes) / n).clamp(0.0, 1.0);
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).max(0.0).sqrt();
    ((center - margin) / denom).clamp(0.0, 1.0)
}

/// Configuration controlling online bandit adaptation and Schmitt-trigger rule hysteresis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HysteresisConfig {
    /// Minimum identical confirmations needed before proposing a Stage 1 rule promotion.
    pub promote_min_confirmations: u32,
    /// Minimum Wilson lower bound accuracy required to enter the promoted state.
    pub promote_min_lower_ci: f64,
    /// z-score used in [`wilson_lower_bound`] (`1.28` corresponds to a 90% one-sided bound).
    pub wilson_z: f64,
    /// Accuracy threshold below which an already-promoted pattern is demoted (lower than
    /// promotion threshold to create an anti-chatter deadband).
    pub demote_below_accuracy: f64,
    /// UCB exploration multiplier applied to posterior standard deviation.
    pub ucb_exploration: f64,
    /// Maximum absolute log-odds shift Stage 4 may apply to any admissible action.
    pub max_log_odds_shift: f64,
    /// Exponential forgetting factor applied per observation (`1.0` = no decay).
    pub forgetting_factor: f64,
    /// Extra penalty multiplier applied to the wrongly chosen action when a correction occurs.
    pub asymmetric_correction_penalty: f64,
}

impl Default for HysteresisConfig {
    fn default() -> Self {
        Self {
            promote_min_confirmations: 3,
            promote_min_lower_ci: 0.60,
            wilson_z: 1.28,
            demote_below_accuracy: 0.45,
            ucb_exploration: 0.35,
            max_log_odds_shift: 0.75,
            forgetting_factor: 1.0,
            asymmetric_correction_penalty: 2.0,
        }
    }
}

/// Target stage for online rule promotion proposals.
///
/// Contains only `Stage1RuleTable` to make it structurally impossible for online learning to
/// propose modifications to Stage 0 (`TrustLattice`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromotionTarget {
    /// Deterministic Stage 1 rule table (still bounded strictly by Stage 0).
    Stage1RuleTable,
}

/// Proposal to promote a repeatedly confirmed pattern into Stage 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RulePromotionProposal<A> {
    /// Stable attribute pattern key (for example, `"sender:billing@acme.example"`).
    pub pattern_key: String,
    /// Target destination consistently preferred by the owner.
    pub target_action: A,
    /// Confirmations supporting `target_action`.
    pub confirmations: u32,
    /// Total observations recorded for `pattern_key`.
    pub total_observations: u32,
    /// Wilson lower confidence bound achieved at proposal time.
    pub lower_ci_accuracy: f64,
    /// Stage permitted to accept this rule (`Stage1RuleTable` only).
    pub stage_target: PromotionTarget,
}

/// Outcome returned from [`BanditCalibrator::observe`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationUpdate<A> {
    /// Newly promoted Stage 1 rule proposal, if a pattern crossed the upper hysteresis threshold.
    pub promoted: Option<RulePromotionProposal<A>>,
    /// Pattern key demoted after dropping below the lower hysteresis threshold.
    pub demoted_pattern: Option<String>,
}

/// Closed-loop feedback event supplied by the host after a routing decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedbackEvent<A> {
    /// Action originally emitted (or chosen) by the engine.
    pub action_chosen: A,
    /// User-corrected action when the decision was wrong (`None` confirms `action_chosen`).
    pub corrected_to: Option<A>,
    /// Normalized positive reward weight (typically `1.0`).
    pub reward: f64,
    /// Optional deterministic pattern key for hysteresis rule-promotion tracking.
    pub pattern_key: Option<String>,
    /// Optional context key for contextual Beta-Bernoulli preference updates.
    pub context_key: Option<String>,
    /// Caller-supplied event timestamp in milliseconds (no ambient clock).
    pub now_ms: i64,
}

impl<A> FeedbackEvent<A> {
    /// Constructs a positive confirmation event for `action_chosen`.
    pub fn confirmed(action_chosen: A, reward: f64, now_ms: i64) -> Self {
        Self {
            action_chosen,
            corrected_to: None,
            reward,
            pattern_key: None,
            context_key: None,
            now_ms,
        }
    }

    /// Constructs a user correction event moving `action_chosen` to `corrected_to`.
    pub fn corrected(action_chosen: A, corrected_to: A, reward: f64, now_ms: i64) -> Self {
        Self {
            action_chosen,
            corrected_to: Some(corrected_to),
            reward,
            pattern_key: None,
            context_key: None,
            now_ms,
        }
    }

    /// Attaches a pattern key for Stage 1 rule-promotion tracking.
    #[must_use]
    pub fn with_pattern_key(mut self, pattern_key: impl Into<String>) -> Self {
        self.pattern_key = Some(pattern_key.into());
        self
    }

    /// Attaches a context key for contextual bandit preference tracking.
    #[must_use]
    pub fn with_context_key(mut self, context_key: impl Into<String>) -> Self {
        self.context_key = Some(context_key.into());
        self
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct PatternStats<A: Ord> {
    target_counts: BTreeMap<A, u32>,
    total: u32,
    promoted_action: Option<A>,
}

impl<A: Ord> PatternStats<A> {
    fn new() -> Self {
        Self {
            target_counts: BTreeMap::new(),
            total: 0,
            promoted_action: None,
        }
    }
}

/// Privacy-monotone Beta-Bernoulli online calibrator with Schmitt-trigger rule promotion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BanditCalibrator<A: Clone + Ord> {
    config: HysteresisConfig,
    global_posteriors: BTreeMap<A, BetaPosterior>,
    contextual_posteriors: BTreeMap<(String, A), BetaPosterior>,
    patterns: BTreeMap<String, PatternStats<A>>,
}

impl<A: Clone + Ord> Default for BanditCalibrator<A> {
    fn default() -> Self {
        Self::new(HysteresisConfig::default())
    }
}

impl<A: Clone + Ord> BanditCalibrator<A> {
    /// Creates an empty calibrator using `config`.
    pub fn new(config: HysteresisConfig) -> Self {
        Self {
            config,
            global_posteriors: BTreeMap::new(),
            contextual_posteriors: BTreeMap::new(),
            patterns: BTreeMap::new(),
        }
    }

    /// Returns the active hysteresis and exploration configuration.
    pub fn config(&self) -> HysteresisConfig {
        self.config
    }

    /// Returns the global posterior for `action` (cold `Beta(1, 1)` prior if unseen).
    pub fn posterior(&self, action: &A) -> BetaPosterior {
        self.global_posteriors
            .get(action)
            .copied()
            .unwrap_or_default()
    }

    /// Returns the contextual posterior for `(context_key, action)`, if observed.
    pub fn contextual_posterior(&self, context_key: &str, action: &A) -> Option<BetaPosterior> {
        self.contextual_posteriors
            .get(&(context_key.to_string(), action.clone()))
            .copied()
    }

    /// Lists all currently promoted Stage 1 rule proposals.
    pub fn active_promotions(&self) -> Vec<RulePromotionProposal<A>> {
        self.patterns
            .iter()
            .filter_map(|(pattern_key, stats)| {
                let target_action = stats.promoted_action.clone()?;
                let confirmations = stats
                    .target_counts
                    .get(&target_action)
                    .copied()
                    .unwrap_or(0);
                let lower_ci_accuracy =
                    wilson_lower_bound(confirmations, stats.total, self.config.wilson_z);
                Some(RulePromotionProposal {
                    pattern_key: pattern_key.clone(),
                    target_action,
                    confirmations,
                    total_observations: stats.total,
                    lower_ci_accuracy,
                    stage_target: PromotionTarget::Stage1RuleTable,
                })
            })
            .collect()
    }

    /// Incorporates one feedback event and checks hysteresis promotion / demotion thresholds.
    pub fn observe(&mut self, event: &FeedbackEvent<A>) -> CalibrationUpdate<A> {
        let weight = if event.reward.is_finite() {
            event.reward.clamp(0.0, 5.0)
        } else {
            0.0
        };
        let decay = self.config.forgetting_factor;

        let target_action = match &event.corrected_to {
            None => {
                self.global_posteriors
                    .entry(event.action_chosen.clone())
                    .or_default()
                    .update(true, weight, decay);
                if let Some(ctx_key) = &event.context_key {
                    self.contextual_posteriors
                        .entry((ctx_key.clone(), event.action_chosen.clone()))
                        .or_default()
                        .update(true, weight, decay);
                }
                event.action_chosen.clone()
            }
            Some(correct) => {
                let penalty = weight * self.config.asymmetric_correction_penalty;
                if correct != &event.action_chosen {
                    self.global_posteriors
                        .entry(event.action_chosen.clone())
                        .or_default()
                        .update(false, penalty, decay);
                    if let Some(ctx_key) = &event.context_key {
                        self.contextual_posteriors
                            .entry((ctx_key.clone(), event.action_chosen.clone()))
                            .or_default()
                            .update(false, penalty, decay);
                    }
                }
                self.global_posteriors
                    .entry(correct.clone())
                    .or_default()
                    .update(true, weight, decay);
                if let Some(ctx_key) = &event.context_key {
                    self.contextual_posteriors
                        .entry((ctx_key.clone(), correct.clone()))
                        .or_default()
                        .update(true, weight, decay);
                }
                correct.clone()
            }
        };

        let mut promoted = None;
        let mut demoted_pattern = None;

        if let Some(pattern_key) = &event.pattern_key {
            let stats = self
                .patterns
                .entry(pattern_key.clone())
                .or_insert_with(PatternStats::new);
            stats.total = stats.total.saturating_add(1);
            *stats
                .target_counts
                .entry(target_action.clone())
                .or_insert(0) += 1;

            if let Some(current_promoted) = &stats.promoted_action {
                let hits = stats
                    .target_counts
                    .get(current_promoted)
                    .copied()
                    .unwrap_or(0);
                let empirical_acc = f64::from(hits) / f64::from(stats.total.max(1));
                if empirical_acc < self.config.demote_below_accuracy {
                    stats.promoted_action = None;
                    demoted_pattern = Some(pattern_key.clone());
                }
            } else {
                let confirmations = stats
                    .target_counts
                    .get(&target_action)
                    .copied()
                    .unwrap_or(0);
                let lower_ci = wilson_lower_bound(confirmations, stats.total, self.config.wilson_z);
                if confirmations >= self.config.promote_min_confirmations
                    && lower_ci >= self.config.promote_min_lower_ci
                {
                    stats.promoted_action = Some(target_action.clone());
                    promoted = Some(RulePromotionProposal {
                        pattern_key: pattern_key.clone(),
                        target_action,
                        confirmations,
                        total_observations: stats.total,
                        lower_ci_accuracy: lower_ci,
                        stage_target: PromotionTarget::Stage1RuleTable,
                    });
                }
            }
        }

        CalibrationUpdate {
            promoted,
            demoted_pattern,
        }
    }

    /// Computes a bounded, privacy-monotone log-odds shift for `action`.
    ///
    /// Strictly returns `0.0` when `action` is not in `admissible` or has zero feedback history.
    pub fn log_odds_shift(
        &self,
        admissible: &Admissible<A>,
        context_key: Option<&str>,
        action: &A,
    ) -> f64 {
        if !admissible.contains(action) {
            return 0.0;
        }
        let global = self.posterior(action);
        let contextual = context_key.and_then(|k| self.contextual_posterior(k, action));

        if global.is_cold() && contextual.is_none_or(BetaPosterior::is_cold) {
            return 0.0;
        }

        let ucb = match contextual {
            Some(ctx_post) if !ctx_post.is_cold() => {
                0.7 * ctx_post.ucb(self.config.ucb_exploration)
                    + 0.3 * global.ucb(self.config.ucb_exploration)
            }
            _ => global.ucb(self.config.ucb_exploration),
        };

        // Center around neutral 0.5 and bound strictly to [-max_log_odds_shift, +max_log_odds_shift].
        let max_shift = self.config.max_log_odds_shift.max(0.0);
        ((ucb - 0.5) * 2.0 * max_shift).clamp(-max_shift, max_shift)
    }

    /// Filters `scores` strictly to `admissible` and adds each action's [`Self::log_odds_shift`].
    pub fn adjust_raw_scores(
        &self,
        admissible: &Admissible<A>,
        context_key: Option<&str>,
        scores: &mut Vec<(A, f64)>,
    ) {
        scores.retain(|(action, _)| admissible.contains(action));
        for (action, score) in scores.iter_mut() {
            if score.is_finite() {
                *score += self.log_odds_shift(admissible, context_key, action);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{Candidate, Integrity, Secrecy, SinkClearance, TrustLabel, TrustLattice};

    fn admit(actions: &[&'static str]) -> Admissible<&'static str> {
        let lattice = TrustLattice::new();
        let label = TrustLabel::new(
            Secrecy::PersonalPrivate,
            Integrity::OwnerTrusted,
            ["owner"],
            false,
        );
        lattice.admit(
            &label,
            actions
                .iter()
                .map(|&a| Candidate {
                    action: a,
                    clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
                })
                .collect(),
            0,
        )
    }

    #[test]
    fn cold_start_shift_is_zero_and_asymmetric_correction_penalizes_harder() {
        let mut cal = BanditCalibrator::default();
        let allowed = admit(&["local", "archive"]);
        assert_eq!(cal.log_odds_shift(&allowed, None, &"local"), 0.0);

        cal.observe(&FeedbackEvent::corrected("local", "archive", 1.0, 100));
        let wrong = cal.posterior(&"local");
        let right = cal.posterior(&"archive");
        assert!(
            wrong.beta > right.alpha,
            "wrong arm receives asymmetric penalty"
        );
        assert!(
            cal.log_odds_shift(&allowed, None, &"archive")
                > cal.log_odds_shift(&allowed, None, &"local")
        );
    }

    #[test]
    fn hysteresis_promotes_holds_deadband_and_demotes() {
        let mut cal = BanditCalibrator::default();
        let pattern = "sender:billing@acme.example";

        // 1/1 and 2/2 stay below Wilson threshold (0.60 at z=1.28).
        for t in 1..=2 {
            let upd = cal.observe(
                &FeedbackEvent::corrected("inbox", "finance", 1.0, t).with_pattern_key(pattern),
            );
            assert!(upd.promoted.is_none());
            assert!(upd.demoted_pattern.is_none());
        }

        // 3/3 crosses promotion threshold (Wilson lower bound ~0.647 >= 0.60).
        let upd3 = cal.observe(
            &FeedbackEvent::corrected("inbox", "finance", 1.0, 3).with_pattern_key(pattern),
        );
        let prop = upd3.promoted.expect("should promote on 3/3");
        assert_eq!(prop.target_action, "finance");
        assert_eq!(prop.stage_target, PromotionTarget::Stage1RuleTable);
        assert!(prop.lower_ci_accuracy >= 0.60);

        // 3/4 = 0.75, 3/5 = 0.60, 3/6 = 0.50 stay inside deadband (>= 0.45) — no chatter!
        for t in 4..=6 {
            let upd = cal.observe(
                &FeedbackEvent::corrected("finance", "inbox", 1.0, t).with_pattern_key(pattern),
            );
            assert!(upd.demoted_pattern.is_none());
        }
        assert_eq!(cal.active_promotions().len(), 1);

        // 3/7 = 0.4286 < 0.45 triggers demotion.
        let upd7 = cal.observe(
            &FeedbackEvent::corrected("finance", "inbox", 1.0, 7).with_pattern_key(pattern),
        );
        assert_eq!(upd7.demoted_pattern.as_deref(), Some(pattern));
        assert_eq!(cal.active_promotions(), []);
    }

    #[test]
    fn bandit_is_strictly_privacy_monotone() {
        let mut cal = BanditCalibrator::default();
        for t in 0..100 {
            cal.observe(&FeedbackEvent::confirmed("cloud-tier", 1.0, t));
        }

        // cloud-tier is NOT in the admissible set for a local-only event.
        let local_only = admit(&["local-slm"]);
        assert_eq!(cal.log_odds_shift(&local_only, None, &"cloud-tier"), 0.0);

        let mut scores = vec![("cloud-tier", 10.0), ("local-slm", 0.5)];
        cal.adjust_raw_scores(&local_only, None, &mut scores);
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].0, "local-slm");
    }

    #[test]
    fn contextual_preference_steers_shift() {
        let mut cal = BanditCalibrator::default();
        let allowed = admit(&["a", "b"]);
        for t in 0..5 {
            cal.observe(&FeedbackEvent::corrected("b", "a", 1.0, t).with_context_key("ctx:ops"));
            cal.observe(
                &FeedbackEvent::corrected("a", "b", 1.0, t + 10).with_context_key("ctx:personal"),
            );
        }
        assert!(
            cal.log_odds_shift(&allowed, Some("ctx:ops"), &"a")
                > cal.log_odds_shift(&allowed, Some("ctx:personal"), &"a")
        );
        assert!(
            cal.log_odds_shift(&allowed, Some("ctx:personal"), &"b")
                > cal.log_odds_shift(&allowed, Some("ctx:ops"), &"b")
        );
    }
}
