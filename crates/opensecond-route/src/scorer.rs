//! Stage 2: Pluggable semantic scoring ports, pure-Rust centroid scorer, and fast/deep cascade.
//!
//! No ML runtime or tensor crate is linked here. Any embedding model (dual-encoder, sentence
//! transformer, or future latent predictor) plugs in by supplying dense vectors to
//! [`CentroidScorer`] or by implementing [`SemanticScorer`].
//!
//! [`CascadeScorer`] composes a cheap Stage 2a scorer with a slower Stage 2b fallback (such as a
//! resident small language model) and invokes Stage 2b **only** when the top-1/top-2 probability
//! margin drops below `escalate_below_margin` or syntax saturation exceeds
//! `max_fast_syntax_fraction`.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::lattice::Admissible;

/// Uncertainty diagnostics extracted alongside a [`ScoreDistribution`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScorerUncertainty {
    /// Gap between the highest and second-highest probability (`1.0` for singleton, `0.0` for
    /// empty).
    pub top2_margin: f64,
    /// Fraction of forced grammar syntax tokens in a constrained generator output (`0.0` for pure
    /// embedding scorers; values above ~`0.40` warn of GBNF logprob saturation).
    pub forced_syntax_fraction: f64,
    /// Whether the scorer emits calibrated probabilities rather than heuristic rankings.
    pub calibrated: bool,
}

/// Score entry for a single admissible action.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionScore<A> {
    /// Candidate destination action (guaranteed present in [`Admissible<A>`]).
    pub action: A,
    /// Unnormalized model or cosine similarity score before softmax normalization.
    pub raw_score: f64,
    /// Normalized probability in `[0.0, 1.0]`.
    pub probability: f64,
}

/// Ranked probability distribution aligned strictly to [`Admissible<A>`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoreDistribution<A> {
    /// Scored actions sorted descending by `probability`.
    pub scores: Vec<ActionScore<A>>,
    /// Margin and saturation diagnostics for Stage 2b cascade and Stage 3 conformal gating.
    pub uncertainty: ScorerUncertainty,
    /// Label naming which scorer produced this distribution (for example, `"centroid:300m"`).
    pub stage_tag: String,
    /// Whether a [`CascadeScorer`] escalated this request to its deep Stage 2b scorer.
    pub escalated_to_deep: bool,
}

impl<A> ScoreDistribution<A> {
    /// Builds a distribution by softmax-normalizing raw scores strictly for actions present in
    /// `admissible`.
    ///
    /// Actions missing from `raw` receive `0.0`; non-finite scores are replaced with `0.0`;
    /// actions not in `admissible` are dropped unconditionally.
    pub fn from_raw_scores(
        admissible: &Admissible<A>,
        raw: &[(A, f64)],
        temperature: f64,
        stage_tag: impl Into<String>,
        forced_syntax_fraction: f64,
        calibrated: bool,
    ) -> Self
    where
        A: Clone + PartialEq,
    {
        let tau = if temperature.is_finite() {
            temperature.max(1e-6)
        } else {
            1.0
        };
        let mut entries: Vec<(A, f64)> = admissible
            .iter()
            .map(|action| {
                let score = raw
                    .iter()
                    .find(|(a, _)| a == action)
                    .map_or(0.0, |(_, s)| if s.is_finite() { *s } else { 0.0 });
                (action.clone(), score)
            })
            .collect();

        let max_logit = entries
            .iter()
            .map(|(_, s)| *s / tau)
            .fold(f64::NEG_INFINITY, f64::max);

        let exps: Vec<f64> = if entries.is_empty() {
            Vec::new()
        } else {
            entries
                .iter()
                .map(|(_, s)| ((*s / tau) - max_logit).exp())
                .collect()
        };
        let sum: f64 = exps.iter().sum();

        let mut scores: Vec<ActionScore<A>> = entries
            .drain(..)
            .zip(exps)
            .map(|((action, raw_score), e)| {
                let probability = if sum > 0.0 && sum.is_finite() {
                    e / sum
                } else {
                    0.0
                };
                ActionScore {
                    action,
                    raw_score,
                    probability,
                }
            })
            .collect();

        sort_scores_desc(&mut scores);
        let top2_margin = compute_top2_margin(&scores);
        let syntax = clamp_unit(forced_syntax_fraction);

        Self {
            scores,
            uncertainty: ScorerUncertainty {
                top2_margin,
                forced_syntax_fraction: syntax,
                calibrated,
            },
            stage_tag: stage_tag.into(),
            escalated_to_deep: false,
        }
    }

    /// Builds a distribution by normalizing caller-supplied probabilities strictly for actions in
    /// `admissible`.
    ///
    /// Negative or non-finite inputs are clamped to `0.0`. If the total mass is zero, a uniform
    /// distribution is emitted across `admissible`.
    pub fn from_probabilities(
        admissible: &Admissible<A>,
        probs: &[(A, f64)],
        stage_tag: impl Into<String>,
        forced_syntax_fraction: f64,
        calibrated: bool,
    ) -> Self
    where
        A: Clone + PartialEq,
    {
        let raw_probs: Vec<(A, f64)> = admissible
            .iter()
            .map(|action| {
                let p = probs
                    .iter()
                    .find(|(a, _)| a == action)
                    .map_or(
                        0.0,
                        |(_, v)| {
                            if v.is_finite() && *v > 0.0 { *v } else { 0.0 }
                        },
                    );
                (action.clone(), p)
            })
            .collect();

        let sum: f64 = raw_probs.iter().map(|(_, p)| *p).sum();
        let count = raw_probs.len();
        let uniform = if count > 0 {
            1.0 / f64::from(u32::try_from(count).unwrap_or(u32::MAX))
        } else {
            0.0
        };

        let mut scores: Vec<ActionScore<A>> = raw_probs
            .into_iter()
            .map(|(action, p)| {
                let probability = if sum > 0.0 && sum.is_finite() {
                    p / sum
                } else {
                    uniform
                };
                ActionScore {
                    action,
                    raw_score: p,
                    probability,
                }
            })
            .collect();

        sort_scores_desc(&mut scores);
        let top2_margin = compute_top2_margin(&scores);
        let syntax = clamp_unit(forced_syntax_fraction);

        Self {
            scores,
            uncertainty: ScorerUncertainty {
                top2_margin,
                forced_syntax_fraction: syntax,
                calibrated,
            },
            stage_tag: stage_tag.into(),
            escalated_to_deep: false,
        }
    }

    /// Returns the highest-ranked action score, if non-empty.
    pub fn top(&self) -> Option<&ActionScore<A>> {
        self.scores.first()
    }

    /// Looks up the normalized probability assigned to `action`.
    pub fn probability_of(&self, action: &A) -> Option<f64>
    where
        A: PartialEq,
    {
        self.scores
            .iter()
            .find(|entry| &entry.action == action)
            .map(|entry| entry.probability)
    }
}

fn clamp_unit(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn sort_scores_desc<A>(scores: &mut [ActionScore<A>]) {
    scores.sort_by(|a, b| {
        b.probability
            .partial_cmp(&a.probability)
            .unwrap_or(Ordering::Equal)
    });
}

fn compute_top2_margin<A>(scores: &[ActionScore<A>]) -> f64 {
    match scores {
        [] => 0.0,
        [_] => 1.0,
        [first, second, ..] => (first.probability - second.probability).max(0.0),
    }
}

/// Zero-I/O hexagonal port for Stage 2 semantic scoring strictly over `&Admissible<A>`.
pub trait SemanticScorer<Ctx, A>: Send + Sync {
    /// Scores the actions carried inside `admissible`.
    fn score(&self, ctx: &Ctx, admissible: &Admissible<A>) -> ScoreDistribution<A>;
}

impl<Ctx, A> SemanticScorer<Ctx, A> for Box<dyn SemanticScorer<Ctx, A>> {
    fn score(&self, ctx: &Ctx, admissible: &Admissible<A>) -> ScoreDistribution<A> {
        (**self).score(ctx, admissible)
    }
}

/// Zero-ML baseline scorer assigning equal probability across all admissible actions.
#[derive(Clone, Copy, Debug, Default)]
pub struct UniformScorer;

impl<Ctx, A: Clone + PartialEq + Send + Sync> SemanticScorer<Ctx, A> for UniformScorer {
    fn score(&self, _ctx: &Ctx, admissible: &Admissible<A>) -> ScoreDistribution<A> {
        ScoreDistribution::from_probabilities(admissible, &[], "uniform", 0.0, false)
    }
}

/// Context capability exposing a precomputed embedding vector for [`CentroidScorer`].
pub trait EmbeddingContext {
    /// Returns the input embedding vector, if one was computed by the host.
    fn embedding(&self) -> Option<&[f32]>;
}

/// Returns an L2-normalized copy of `vec`, or a zero vector if the norm is zero or non-finite.
pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f64 = vec
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            x * x
        })
        .sum();
    if !norm_sq.is_finite() || norm_sq <= 0.0 {
        return vec![0.0; vec.len()];
    }
    let inv_norm = norm_sq.sqrt().recip();
    vec.iter()
        .map(|&v| {
            let scaled = f64::from(v) * inv_norm;
            #[allow(clippy::cast_possible_truncation)]
            let out = scaled as f32;
            out
        })
        .collect()
}

/// Computes cosine similarity clamped to `[-1.0, 1.0]`.
///
/// Returns `0.0` on empty slices, mismatched dimensions, zero-norm vectors, or non-finite inputs.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        if !xf.is_finite() || !yf.is_finite() {
            return 0.0;
        }
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    if norm_a <= 0.0 || norm_b <= 0.0 || !dot.is_finite() {
        return 0.0;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
}

/// Pure-Rust prototype-vector scorer using cosine similarity and temperature-scaled softmax.
///
/// Multiple prototypes can be registered per action; an action's raw score is the maximum cosine
/// similarity across its prototypes.
#[derive(Clone, Debug)]
pub struct CentroidScorer<A> {
    prototypes: Vec<(A, Vec<f32>)>,
    temperature: f64,
    missing_prototype_score: f64,
    stage_tag: String,
}

impl<A> Default for CentroidScorer<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A> CentroidScorer<A> {
    /// Creates an empty centroid scorer with default softmax temperature `0.25`.
    pub fn new() -> Self {
        Self {
            prototypes: Vec::new(),
            temperature: 0.25,
            missing_prototype_score: 0.0,
            stage_tag: "centroid".to_string(),
        }
    }

    /// Registers an L2-normalized prototype vector for `action`.
    pub fn add_prototype(&mut self, action: A, vector: &[f32]) {
        self.prototypes.push((action, l2_normalize(vector)));
    }

    /// Builder variant of [`Self::add_prototype`].
    #[must_use]
    pub fn with_prototype(mut self, action: A, vector: &[f32]) -> Self {
        self.add_prototype(action, vector);
        self
    }

    /// Sets the softmax temperature (smaller values sharpen probabilities).
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        if temperature.is_finite() && temperature > 0.0 {
            self.temperature = temperature;
        }
        self
    }

    /// Sets the fallback similarity score used when an action has no registered prototype.
    #[must_use]
    pub fn with_missing_prototype_score(mut self, score: f64) -> Self {
        if score.is_finite() {
            self.missing_prototype_score = score;
        }
        self
    }

    /// Sets the trace label emitted in [`ScoreDistribution::stage_tag`].
    #[must_use]
    pub fn with_stage_tag(mut self, tag: impl Into<String>) -> Self {
        self.stage_tag = tag.into();
        self
    }

    /// Performs an exponential moving update on the first prototype matching `action`, or inserts
    /// a new prototype if none exists.
    pub fn update_centroid(&mut self, action: A, sample: &[f32], learning_rate: f32)
    where
        A: PartialEq,
    {
        let norm_sample = l2_normalize(sample);
        let lr = if learning_rate.is_finite() {
            learning_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some((_, proto)) = self.prototypes.iter_mut().find(|(a, _)| a == &action)
            && proto.len() == norm_sample.len()
        {
            let blended: Vec<f32> = proto
                .iter()
                .zip(norm_sample.iter())
                .map(|(&p, &s)| (1.0 - lr) * p + lr * s)
                .collect();
            *proto = l2_normalize(&blended);
            return;
        }
        self.prototypes.push((action, norm_sample));
    }
}

impl<Ctx, A> SemanticScorer<Ctx, A> for CentroidScorer<A>
where
    Ctx: EmbeddingContext,
    A: Clone + PartialEq + Send + Sync,
{
    fn score(&self, ctx: &Ctx, admissible: &Admissible<A>) -> ScoreDistribution<A> {
        let Some(query) = ctx.embedding() else {
            return ScoreDistribution::from_raw_scores(
                admissible,
                &[],
                self.temperature,
                self.stage_tag.clone(),
                0.0,
                false,
            );
        };
        let norm_query = l2_normalize(query);
        let raw: Vec<(A, f64)> = admissible
            .iter()
            .map(|action| {
                let best = self
                    .prototypes
                    .iter()
                    .filter(|(a, _)| a == action)
                    .map(|(_, proto)| cosine_similarity(&norm_query, proto))
                    .fold(f64::NEG_INFINITY, f64::max);
                let score = if best.is_finite() {
                    best
                } else {
                    self.missing_prototype_score
                };
                (action.clone(), score)
            })
            .collect();

        ScoreDistribution::from_raw_scores(
            admissible,
            &raw,
            self.temperature,
            self.stage_tag.clone(),
            0.0,
            true,
        )
    }
}

/// Two-tier scorer that invokes `deep` only when `fast` is uncertain.
///
/// Escalation fires when `admissible.len() > 1` and either:
/// - `fast.uncertainty.top2_margin < escalate_below_margin`, or
/// - `fast.uncertainty.forced_syntax_fraction > max_fast_syntax_fraction`.
#[derive(Clone, Debug)]
pub struct CascadeScorer<S1, S2> {
    /// Fast, low-latency Stage 2a scorer (for example, [`CentroidScorer`]).
    pub fast: S1,
    /// Deeper Stage 2b fallback scorer (for example, a resident small language model).
    pub deep: S2,
    /// Top-1/top-2 probability margin below which Stage 2b is invoked.
    pub escalate_below_margin: f64,
    /// Forced syntax fraction above which Stage 2b is invoked (defaults to `1.0`).
    pub max_fast_syntax_fraction: f64,
}

impl<S1, S2> CascadeScorer<S1, S2> {
    /// Creates a new cascade escalating when `top2_margin < escalate_below_margin`.
    pub fn new(fast: S1, deep: S2, escalate_below_margin: f64) -> Self {
        Self {
            fast,
            deep,
            escalate_below_margin,
            max_fast_syntax_fraction: 1.0,
        }
    }

    /// Configures a forced-syntax saturation threshold that also triggers Stage 2b escalation.
    #[must_use]
    pub fn with_max_fast_syntax_fraction(mut self, limit: f64) -> Self {
        self.max_fast_syntax_fraction = clamp_unit(limit);
        self
    }
}

impl<Ctx, A, S1, S2> SemanticScorer<Ctx, A> for CascadeScorer<S1, S2>
where
    S1: SemanticScorer<Ctx, A>,
    S2: SemanticScorer<Ctx, A>,
{
    fn score(&self, ctx: &Ctx, admissible: &Admissible<A>) -> ScoreDistribution<A> {
        let first = self.fast.score(ctx, admissible);
        if admissible.len() <= 1 {
            return first;
        }
        let low_margin = first.uncertainty.top2_margin < self.escalate_below_margin;
        let saturated = first.uncertainty.forced_syntax_fraction > self.max_fast_syntax_fraction;
        if !low_margin && !saturated {
            return first;
        }
        let mut deeper = self.deep.score(ctx, admissible);
        deeper.escalated_to_deep = true;
        deeper
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use super::*;
    use crate::lattice::{Candidate, Integrity, Secrecy, SinkClearance, TrustLabel, TrustLattice};

    struct VecCtx(Option<Vec<f32>>);

    impl EmbeddingContext for VecCtx {
        fn embedding(&self) -> Option<&[f32]> {
            self.0.as_deref()
        }
    }

    struct CountingScorer {
        calls: Arc<AtomicUsize>,
        probs: Vec<(&'static str, f64)>,
        tag: &'static str,
    }

    impl SemanticScorer<VecCtx, &'static str> for CountingScorer {
        fn score(
            &self,
            _ctx: &VecCtx,
            admissible: &Admissible<&'static str>,
        ) -> ScoreDistribution<&'static str> {
            self.calls.fetch_add(1, AtomicOrdering::SeqCst);
            ScoreDistribution::from_probabilities(admissible, &self.probs, self.tag, 0.0, true)
        }
    }

    fn admit_actions(actions: &[&'static str]) -> Admissible<&'static str> {
        let lattice = TrustLattice::new();
        let label = TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true);
        lattice.admit(
            &label,
            actions
                .iter()
                .map(|&a| Candidate {
                    action: a,
                    clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
                })
                .collect(),
            0,
        )
    }

    #[test]
    fn cosine_and_normalize_handle_edge_cases() {
        assert_eq!(l2_normalize(&[0.0, 0.0]), vec![0.0, 0.0]);
        assert!((cosine_similarity(&[3.0, 0.0], &[5.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-12);
        assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-12);
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::NAN], &[1.0]), 0.0);
    }

    #[test]
    fn centroid_scorer_ranks_prototypes_and_computes_margin() {
        let admitted = admit_actions(&["ops", "billing", "personal"]);
        let scorer = CentroidScorer::new()
            .with_temperature(0.2)
            .with_prototype("ops", &[1.0, 0.0])
            .with_prototype("billing", &[0.0, 1.0])
            .with_prototype("personal", &[-1.0, 0.0])
            .with_stage_tag("centroid:test");

        let dist = scorer.score(&VecCtx(Some(vec![0.98, 0.15])), &admitted);
        assert_eq!(dist.top().unwrap().action, "ops");
        assert!(dist.uncertainty.top2_margin > 0.7);
        assert_eq!(dist.stage_tag, "centroid:test");
        assert!(!dist.escalated_to_deep);
    }

    #[test]
    fn score_distribution_strips_out_of_admissible_actions() {
        let admitted = admit_actions(&["local"]);
        let dist = ScoreDistribution::from_raw_scores(
            &admitted,
            &[("local", 0.1), ("cloud-forbidden", 999.0)],
            0.1,
            "evil",
            0.0,
            true,
        );
        assert_eq!(dist.scores.len(), 1);
        assert_eq!(dist.scores[0].action, "local");
        assert!((dist.scores[0].probability - 1.0).abs() < 1e-12);
        assert!((dist.uncertainty.top2_margin - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cascade_scorer_only_calls_deep_below_margin() {
        let admitted = admit_actions(&["a", "b"]);
        let deep_calls_confident = Arc::new(AtomicUsize::new(0));
        let confident = CascadeScorer::new(
            CountingScorer {
                calls: Arc::new(AtomicUsize::new(0)),
                probs: vec![("a", 0.90), ("b", 0.10)],
                tag: "fast",
            },
            CountingScorer {
                calls: Arc::clone(&deep_calls_confident),
                probs: vec![("b", 0.95), ("a", 0.05)],
                tag: "deep",
            },
            0.20,
        );
        let res = confident.score(&VecCtx(None), &admitted);
        assert_eq!(deep_calls_confident.load(AtomicOrdering::SeqCst), 0);
        assert!(!res.escalated_to_deep);
        assert_eq!(res.top().unwrap().action, "a");

        let deep_calls_ambiguous = Arc::new(AtomicUsize::new(0));
        let ambiguous = CascadeScorer::new(
            CountingScorer {
                calls: Arc::new(AtomicUsize::new(0)),
                probs: vec![("a", 0.54), ("b", 0.46)],
                tag: "fast",
            },
            CountingScorer {
                calls: Arc::clone(&deep_calls_ambiguous),
                probs: vec![("b", 0.88), ("a", 0.12)],
                tag: "deep",
            },
            0.20,
        );
        let res2 = ambiguous.score(&VecCtx(None), &admitted);
        assert_eq!(deep_calls_ambiguous.load(AtomicOrdering::SeqCst), 1);
        assert!(res2.escalated_to_deep);
        assert_eq!(res2.stage_tag, "deep");
        assert_eq!(res2.top().unwrap().action, "b");
    }
}
