//! Stage 3: Finite-sample split-conformal selective abstention gate.
//!
//! Static probability thresholds drift whenever models, quantizations, prompts, or languages
//! change. Given a calibration slice of nonconformity scores `e_i = 1 - p_hat(y_i | x_i)` at
//! target miscoverage `alpha` in `(0, 1)`, [`SplitConformalGate`] computes the finite-sample
//! empirical quantile:
//!
//! `q_hat = Quantile_{ceil((n + 1) * (1 - alpha)) / n}({ e_1, ..., e_n })`
//!
//! At decision time, the prediction set is:
//!
//! `C_alpha(x) = { a in A_safe : 1 - p_hat(a | x) <= q_hat }`
//!
//! Only a singleton prediction set (`|C_alpha| == 1`) commits automatically (subject to optional
//! syntax-saturation and raw-score quality checks). Empty or multi-element sets fail safe via
//! [`ConformalVerdict::Abstain`], never guessing across Spaces or privacy boundaries.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scorer::ScoreDistribution;

/// Small slack compensating for IEEE-754 rounding on exact boundary comparisons (`1.0 - p == q`).
const BOUNDARY_EPS: f64 = 1e-12;

/// Validation errors when constructing or fitting a [`SplitConformalGate`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ConformalError {
    /// Target miscoverage `alpha` must be finite and strictly inside `(0.0, 1.0)`.
    #[error("alpha must be finite and strictly in (0, 1), got {0}")]
    InvalidAlpha(f64),
    /// Quantile `q_hat` must be finite and inside `[0.0, 1.0]`.
    #[error("q_hat must be finite and in [0, 1], got {0}")]
    InvalidQuantile(f64),
    /// Calibration requires at least one held-out nonconformity score.
    #[error("calibration set must not be empty")]
    EmptyCalibrationSet,
    /// Calibration scores must be finite and within `[0.0, 1.0]`.
    #[error("calibration score must be finite and in [0, 1]")]
    NonFiniteScore,
}

/// Reason Stage 3 refused to commit automatically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbstainReason {
    /// No candidate met `1 - p(a | x) <= q_hat`.
    EmptyPredictionSet,
    /// Two or more candidates remained plausible inside `C_alpha(x)`.
    AmbiguousPredictionSet,
    /// Constrained generator output exceeded the forced-syntax saturation threshold.
    SyntaxSaturation,
    /// Top admissible action fell below the configured minimum raw score floor.
    BelowQualityFloor,
}

/// Output of Stage 3 conformal gating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConformalVerdict<A> {
    /// Unique admissible action satisfied coverage, saturation, and quality checks.
    Commit(A),
    /// Safe abstention carrying the prediction set and diagnostic reason.
    Abstain {
        /// Candidates contained in `C_alpha(x)`.
        prediction_set: Vec<A>,
        /// Why automatic commitment was withheld.
        reason: AbstainReason,
    },
}

/// Distribution-free, finite-sample split-conformal abstention gate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitConformalGate {
    alpha: f64,
    q_hat: f64,
    calibration_size: usize,
    max_forced_syntax_fraction: f64,
    min_top_raw_score: Option<f64>,
}

impl SplitConformalGate {
    /// Fits `q_hat` from held-out nonconformity scores `e_i = 1 - p_hat(y_i | x_i)`.
    ///
    /// When `ceil((n + 1) * (1 - alpha)) > n`, `q_hat` safely saturates at `1.0`.
    ///
    /// # Errors
    ///
    /// Returns [`ConformalError`] if `alpha` is outside `(0, 1)`, `nonconformity_scores` is empty,
    /// or any score is non-finite or outside `[0, 1]`.
    pub fn fit(alpha: f64, nonconformity_scores: &[f64]) -> Result<Self, ConformalError> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(ConformalError::InvalidAlpha(alpha));
        }
        if nonconformity_scores.is_empty() {
            return Err(ConformalError::EmptyCalibrationSet);
        }

        let mut sorted = Vec::with_capacity(nonconformity_scores.len());
        for &score in nonconformity_scores {
            if !score.is_finite() || !(0.0..=1.0).contains(&score) {
                return Err(ConformalError::NonFiniteScore);
            }
            sorted.push(score);
        }
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

        let n = sorted.len();
        #[allow(clippy::cast_precision_loss)]
        let raw_rank = ((n + 1) as f64 * (1.0 - alpha)).ceil();
        let q_hat = if raw_rank > usize_to_f64(n) {
            1.0
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let rank = raw_rank.max(1.0) as usize;
            sorted[rank.saturating_sub(1).min(n - 1)]
        };

        Ok(Self {
            alpha,
            q_hat,
            calibration_size: n,
            max_forced_syntax_fraction: 0.40,
            min_top_raw_score: None,
        })
    }

    /// Fits `q_hat` directly from calibrated probabilities `p_hat(y_i | x_i)` on the true class.
    ///
    /// # Errors
    ///
    /// Returns [`ConformalError`] if `alpha` is invalid, the slice is empty, or any probability is
    /// non-finite or outside `[0, 1]`.
    pub fn fit_from_true_probs(alpha: f64, true_probs: &[f64]) -> Result<Self, ConformalError> {
        let mut scores = Vec::with_capacity(true_probs.len());
        for &p in true_probs {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ConformalError::NonFiniteScore);
            }
            scores.push((1.0 - p).clamp(0.0, 1.0));
        }
        Self::fit(alpha, &scores)
    }

    /// Builds a gate directly from a pre-fitted quantile `q_hat`.
    ///
    /// # Errors
    ///
    /// Returns [`ConformalError`] if `alpha` is outside `(0, 1)` or `q_hat` is outside `[0, 1]`.
    pub fn with_quantile(alpha: f64, q_hat: f64) -> Result<Self, ConformalError> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(ConformalError::InvalidAlpha(alpha));
        }
        if !q_hat.is_finite() || !(0.0..=1.0).contains(&q_hat) {
            return Err(ConformalError::InvalidQuantile(q_hat));
        }
        Ok(Self {
            alpha,
            q_hat,
            calibration_size: 0,
            max_forced_syntax_fraction: 0.40,
            min_top_raw_score: None,
        })
    }

    /// Sets the forced-syntax saturation limit above which Stage 3 abstains.
    #[must_use]
    pub fn with_max_forced_syntax_fraction(mut self, limit: f64) -> Self {
        if limit.is_finite() {
            self.max_forced_syntax_fraction = limit.clamp(0.0, 1.0);
        }
        self
    }

    /// Sets an optional minimum raw score required on the winning action before committing.
    #[must_use]
    pub fn with_min_top_raw_score(mut self, min_raw_score: f64) -> Self {
        if min_raw_score.is_finite() {
            self.min_top_raw_score = Some(min_raw_score);
        }
        self
    }

    /// Target miscoverage bound `alpha`.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Calibrated nonconformity quantile `q_hat`.
    pub fn q_hat(&self) -> f64 {
        self.q_hat
    }

    /// Number of calibration observations used to fit `q_hat` (`0` when supplied directly).
    pub fn calibration_size(&self) -> usize {
        self.calibration_size
    }

    /// Computes the conformal prediction set `C_alpha(x) = { a : 1 - p(a | x) <= q_hat }`.
    pub fn prediction_set<A: Clone>(&self, dist: &ScoreDistribution<A>) -> Vec<A> {
        dist.scores
            .iter()
            .filter(|entry| (1.0 - entry.probability) <= self.q_hat + BOUNDARY_EPS)
            .map(|entry| entry.action.clone())
            .collect()
    }

    /// Evaluates a scored distribution and commits only when `|C_alpha| == 1` and safety checks
    /// pass.
    pub fn evaluate<A: Clone>(&self, dist: &ScoreDistribution<A>) -> ConformalVerdict<A> {
        let prediction_set = self.prediction_set(dist);

        if dist.uncertainty.forced_syntax_fraction > self.max_forced_syntax_fraction {
            return ConformalVerdict::Abstain {
                prediction_set,
                reason: AbstainReason::SyntaxSaturation,
            };
        }

        if prediction_set.len() == 1 {
            if let Some(floor) = self.min_top_raw_score
                && dist.top().is_some_and(|top| top.raw_score < floor)
            {
                return ConformalVerdict::Abstain {
                    prediction_set,
                    reason: AbstainReason::BelowQualityFloor,
                };
            }
            if let Some(winner) = prediction_set.into_iter().next() {
                return ConformalVerdict::Commit(winner);
            }
            return ConformalVerdict::Abstain {
                prediction_set: Vec::new(),
                reason: AbstainReason::EmptyPredictionSet,
            };
        }

        let reason = if prediction_set.is_empty() {
            AbstainReason::EmptyPredictionSet
        } else {
            AbstainReason::AmbiguousPredictionSet
        };
        ConformalVerdict::Abstain {
            prediction_set,
            reason,
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{Candidate, Integrity, Secrecy, SinkClearance, TrustLabel, TrustLattice};

    fn make_dist(probs: &[(&'static str, f64)], syntax: f64) -> ScoreDistribution<&'static str> {
        let lattice = TrustLattice::new();
        let label = TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true);
        let admitted = lattice.admit(
            &label,
            probs
                .iter()
                .map(|&(a, _)| Candidate {
                    action: a,
                    clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
                })
                .collect(),
            0,
        );
        ScoreDistribution::from_probabilities(&admitted, probs, "test", syntax, true)
    }

    #[test]
    fn fit_computes_exact_finite_sample_quantile_and_small_n_failsafe() {
        // n = 10, alpha = 0.20 => ceil(11 * 0.80) = ceil(8.8) = 9 => sorted[8] = 0.90.
        let scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
        let gate = SplitConformalGate::fit(0.20, &scores).unwrap();
        assert!((gate.q_hat() - 0.90).abs() < 1e-12);
        assert_eq!(gate.calibration_size(), 10);

        // n = 5, alpha = 0.10 => ceil(6 * 0.90) = ceil(5.4) = 6 > 5 => q_hat = 1.0.
        let small = SplitConformalGate::fit(0.10, &[0.1, 0.15, 0.2, 0.25, 0.3]).unwrap();
        assert!((small.q_hat() - 1.0).abs() < 1e-12);

        assert_eq!(
            SplitConformalGate::fit(0.0, &[0.2]),
            Err(ConformalError::InvalidAlpha(0.0))
        );
        assert_eq!(
            SplitConformalGate::fit(0.1, &[]),
            Err(ConformalError::EmptyCalibrationSet)
        );
        assert_eq!(
            SplitConformalGate::fit(0.1, &[1.2]),
            Err(ConformalError::NonFiniteScore)
        );
    }

    #[test]
    fn evaluate_commits_only_on_safe_singleton() {
        let gate = SplitConformalGate::with_quantile(0.05, 0.35).unwrap();

        // Singleton: p("a") = 0.82 => 1 - p = 0.18 <= 0.35; p("b") = 0.18 => 0.82 > 0.35.
        assert_eq!(
            gate.evaluate(&make_dist(&[("a", 0.82), ("b", 0.18)], 0.0)),
            ConformalVerdict::Commit("a")
        );

        // Ambiguous: both within q_hat = 0.35? Use q_hat = 0.55 to put both inside C_alpha.
        let wider = SplitConformalGate::with_quantile(0.10, 0.55).unwrap();
        assert_eq!(
            wider.evaluate(&make_dist(&[("a", 0.52), ("b", 0.48)], 0.0)),
            ConformalVerdict::Abstain {
                prediction_set: vec!["a", "b"],
                reason: AbstainReason::AmbiguousPredictionSet,
            }
        );

        // Empty prediction set: max prob 0.40 => 1 - 0.40 = 0.60 > 0.35.
        assert_eq!(
            gate.evaluate(&make_dist(&[("a", 0.40), ("b", 0.35), ("c", 0.25)], 0.0)),
            ConformalVerdict::Abstain {
                prediction_set: vec![],
                reason: AbstainReason::EmptyPredictionSet,
            }
        );

        // Syntax saturation abstains even when probability looks crisp.
        assert_eq!(
            gate.evaluate(&make_dist(&[("a", 0.95), ("b", 0.05)], 0.62)),
            ConformalVerdict::Abstain {
                prediction_set: vec!["a"],
                reason: AbstainReason::SyntaxSaturation,
            }
        );

        // Quality floor abstains when winning raw score is too weak.
        let floor_gate = gate.with_min_top_raw_score(0.70);
        assert_eq!(
            floor_gate.evaluate(&make_dist(&[("a", 0.60), ("b", 0.05)], 0.0)),
            ConformalVerdict::Abstain {
                prediction_set: vec!["a"],
                reason: AbstainReason::BelowQualityFloor,
            }
        );
    }
}
