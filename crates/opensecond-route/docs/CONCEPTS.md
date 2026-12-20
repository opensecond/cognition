# Concepts, Foundations, and Failure Modes in `opensecond-route`

Routing an event inside an AI assistant fails in one of two ways: mixing ML confidence checks directly with privacy policy (so a threshold tweak can leak private data to a cloud model or wrong room), or writing a separate ad-hoc router for every subsystem (inbound intake, in-channel dispatch, and compute tiering).

`opensecond-route` factors all of them into one zero-I/O, clock-free 5-stage decision kernel grounded in five peer-reviewed formalisms.

---

## 1. Stage 0: Decentralized Information Flow Control (DIFC) & Denning Lattices

An event carries a `TrustLabel { secrecy, integrity, readers, cloud_allowed }` and every candidate destination declares a `SinkClearance { max_secrecy, min_integrity, allows_cloud, principal, audience }`. Information may flow from source to sink (`may_flow`) if and only if:

- `!(sink.allows_cloud && !label.cloud_allowed)` (cloud egress ceiling),
- `label.secrecy <= sink.max_secrecy` (confidentiality monotonicity),
- `label.integrity >= sink.min_integrity` (integrity monotonicity),
- `{sink.principal} ∪ sink.audience ⊆ label.readers` (audience containment).

Stage 0 returns `Admissible<A>`, a proof token whose fields are private and which omits `Deserialize`. Because Stages 1–3 only accept `&Admissible<A>`, **strict non-interference** is enforced structurally at compile time: neither rules, nor semantic scorers, nor bandit feedback can evaluate or return a forbidden destination.

Scoped `DeclassificationGrant`s provide the sole auditable escape hatch. A grant is bounded to one `target_principal`, a time window `[issued_at_ms, expires_at_ms)`, a `max_source_secrecy` ceiling, and an explicit `permit_cloud_egress` flag. It **never** waives `min_integrity` or authorizes unlisted `audience` viewers.

*References:* Denning (1976), *A Lattice Model of Secure Information Flow*, CACM. Myers & Liskov (1997, 2000), *Decentralized Information Flow Control*, ACM SOSP / TOCS.

---

## 2. Stage 1: Deterministic RuleTable

Structured signals — origin source, channel, account, sender, reply-pin, and tags — often resolve routing in microseconds with zero ML cost. `RuleTable` sorts rules by `(priority, id)` and executes strictly within `&Admissible<A>`:

- `Force(a)` commits immediately when `a` is admitted; if Stage 0 pruned `a`, the rule is blocked and logged in `blocked_rules`.
- `Exclude(a)` monotonically narrows the admissible set before scoring.
- `Boost { action, delta }` supplies an additive log-odds prior shift for Stage 2.

---

## 3. Stage 2: Frugal Routing & Cascade Scoring

Rather than running a large model on every event, `SemanticScorer` defines a zero-I/O port over `&Admissible<A>`.

- **`CentroidScorer`** stores L2-normalized prototype vectors per action and scores each admitted destination by maximum cosine similarity, temperature-scaled into a `ScoreDistribution`. New destinations require only a prototype vector — zero retraining and zero external ML crates.
- **`CascadeScorer<S1, S2>`** runs a cheap Stage 2a scorer first and invokes Stage 2b only when `admissible.len() > 1` and the top-1/top-2 probability margin drops below `escalate_below_margin` (or forced grammar syntax exceeds `max_fast_syntax_fraction`).

*References:* Chen, Zaharia & Zou (2024), *FrugalGPT*, TMLR. Ding et al. (2024), *HybridLLM*, ICLR. Ong et al. (2025), *RouteLLM*, ICLR.

---

## 4. Stage 3: Finite-Sample Split-Conformal Selective Abstention

Static probability cutoffs drift whenever models, quantizations, prompts, or languages shift. Given held-out calibration nonconformity scores $e_i = 1 - \hat{p}(y_i \mid x_i)$ at target miscoverage $\alpha \in (0, 1)$, `SplitConformalGate::fit` computes:

$$\hat{q} = \text{Quantile}_{\lceil (n + 1)(1 - \alpha) \rceil / n}(\{e_1, \dots, e_n\})$$

At inference time, the prediction set is:

$$C_\alpha(x) = \{ a \in \mathcal{A}_{\text{safe}} : 1 - \hat{p}(a \mid x) \le \hat{q} \}$$

- When `|C_alpha(x)| == 1` (and syntax-saturation plus optional raw-score floor checks pass), the engine emits `RouteOutcome::Routed`.
- Otherwise (`0` or `> 1` candidates, syntax saturation, or weak raw quality), it emits `RouteOutcome::Abstain` with a safe fallback guaranteed to lie inside `Admissible<A>`.

When constrained grammar outputs (for example, GBNF JSON) push forced-syntax fraction above `0.40`, mean sequence logprobs saturate near `1.0` and lose ranking discrimination; abstaining on `SyntaxSaturation` prevents false commits.

*References:* Geifman & El-Yaniv (2017), *Selective Classification for Deep Neural Networks*, NeurIPS. Angelopoulos & Bates (2023), *A Gentle Introduction to Conformal Prediction*, FnTML.

---

## 5. Stage 4: Privacy-Monotone Online Calibration & Hysteresis

Human corrections arrive sparsely and carry asymmetric cost. `BanditCalibrator` updates Beta-Bernoulli posteriors (globally per action and optionally per `context_key`), applying `asymmetric_correction_penalty` to wrong choices and capping adjustments to `[-max_log_odds_shift, +max_log_odds_shift]`.

Repeated consistent corrections on a `pattern_key` trigger a `RulePromotionProposal` targeting `PromotionTarget::Stage1RuleTable` **only** once both `confirmations >= promote_min_confirmations` and the Wilson score lower confidence bound exceeds `promote_min_lower_ci`. Demotion fires only below a lower threshold (`demote_below_accuracy`), creating a Schmitt-trigger deadband that stops borderline thrashing.

`BanditCalibrator` holds no handle to `TrustLattice` and returns `0.0` for any action absent from `&Admissible<A>`.

*References:* Li et al. (2010), *LinUCB*, WWW. Agrawal & Goyal (2013), *Thompson Sampling for Contextual Bandits*, ICML.

---

## Systems Neuroscience Parallel: Thalamus & TRN

| Biological Circuit | Mechanism | `opensecond-route` Stage |
| --- | --- | --- |
| Thalamic Reticular Nucleus (TRN) | Fast GABAergic inhibitory gating suppressing unsafe or irrelevant streams | Stage 0 `TrustLattice` + Stage 1 `RuleTable` |
| Thalamic Relay Nuclei | Low-latency dispatch to specialized cortical workspaces | Stage 2 `SemanticScorer` + Stage 3 `SplitConformalGate` |
| Corticothalamic Feedback | Top-down gain modulation from downstream outcomes | Stage 4 `BanditCalibrator` + Stage 1 rule promotion |

---

## Where the Model Stops Holding

- **Exchangeability assumption:** split-conformal coverage guarantees $P(y \in C_\alpha(x)) \ge 1 - \alpha$ only when test events are exchangeable with the calibration slice. Sudden distribution shifts require recalibration.
- **Label accuracy:** Stage 0 enforces whatever `TrustLabel` and `SinkClearance` the host supplies. Mislabeling a private message as `cloud_allowed: true` defeats non-interference upstream of the crate.
- **Semantic coverage of prototypes:** `CentroidScorer` relies on the quality of host-supplied embeddings and representative prototypes. Cold actions with no prototype fall back to `missing_prototype_score`.
- **Single-label prediction sets:** `DecisionEngine` commits at most one destination per call. Multi-destination fan-out belongs in the caller (for example, invoking the router per track or inspecting the returned `conformal_set`).
- **No built-in persistence:** hosts persist `DecisionTrace`, `BanditCalibrator`, and promoted rules so feedback survives restarts.
