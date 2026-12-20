//! Stage 1: Deterministic, priority-ordered rule evaluation strictly inside [`Admissible<A>`].
//!
//! Structured routing signals (source, channel, account, sender, reply-pin, or tag) often determine
//! the right destination with zero ML inference cost. Because [`RuleTable::evaluate`] accepts only
//! `&Admissible<A>`, even an explicit rule attempting [`RuleAction::Force`] on a destination pruned
//! by Stage 0 is **blocked** and recorded in `blocked_forced_rules` rather than bypassing privacy.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::lattice::Admissible;

/// Structured metadata exposed by a caller's context for attribute-based Stage 1 rules.
///
/// All methods default to `None` / `false` so callers implement only the attributes their domain
/// carries.
pub trait RoutingAttributes {
    /// Transport or origin identifier (for example, `"whatsapp"`, `"slack"`, or `"email"`).
    fn source(&self) -> Option<&str> {
        None
    }

    /// Channel or room identifier (for example, `"eng-alerts"` or `"main"`).
    fn channel(&self) -> Option<&str> {
        None
    }

    /// Account identifier on the origin service.
    fn account(&self) -> Option<&str> {
        None
    }

    /// Sender address, handle, or principal identifier.
    fn sender(&self) -> Option<&str> {
        None
    }

    /// Explicit reply-pin destination key (for example, keeping a reply in its original thread).
    fn reply_pin(&self) -> Option<&str> {
        None
    }

    /// Returns `true` when the event carries `tag`.
    fn has_tag(&self, _tag: &str) -> bool {
        false
    }
}

/// Declarative structured matcher over [`RoutingAttributes`].
///
/// An empty matcher (no field set and no required tags) matches **nothing** to prevent accidental
/// catch-all rules from hijacking traffic.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttributeMatcher {
    /// Exact source match when populated.
    pub source: Option<String>,
    /// Exact channel match when populated.
    pub channel: Option<String>,
    /// Exact account match when populated.
    pub account: Option<String>,
    /// Exact sender match when populated.
    pub sender: Option<String>,
    /// Exact reply-pin match when populated.
    pub reply_pin: Option<String>,
    /// Tags that must all be present on the event.
    pub required_tags: Vec<String>,
}

impl AttributeMatcher {
    /// Creates an empty matcher (matches nothing until at least one constraint is added).
    pub fn new() -> Self {
        Self::default()
    }

    /// Constrains the origin source.
    #[must_use]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Constrains the origin channel.
    #[must_use]
    pub fn with_channel(mut self, channel: impl Into<String>) -> Self {
        self.channel = Some(channel.into());
        self
    }

    /// Constrains the origin account.
    #[must_use]
    pub fn with_account(mut self, account: impl Into<String>) -> Self {
        self.account = Some(account.into());
        self
    }

    /// Constrains the sender.
    #[must_use]
    pub fn with_sender(mut self, sender: impl Into<String>) -> Self {
        self.sender = Some(sender.into());
        self
    }

    /// Constrains the reply-pin key.
    #[must_use]
    pub fn with_reply_pin(mut self, reply_pin: impl Into<String>) -> Self {
        self.reply_pin = Some(reply_pin.into());
        self
    }

    /// Adds a required tag predicate.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.required_tags.push(tag.into());
        self
    }

    /// Returns `true` when at least one constraint is specified and every specified constraint
    /// holds on `ctx`.
    pub fn matches<Ctx: RoutingAttributes>(&self, ctx: &Ctx) -> bool {
        let has_constraint = self.source.is_some()
            || self.channel.is_some()
            || self.account.is_some()
            || self.sender.is_some()
            || self.reply_pin.is_some()
            || !self.required_tags.is_empty();
        if !has_constraint {
            return false;
        }
        if self
            .source
            .as_deref()
            .is_some_and(|v| ctx.source() != Some(v))
        {
            return false;
        }
        if self
            .channel
            .as_deref()
            .is_some_and(|v| ctx.channel() != Some(v))
        {
            return false;
        }
        if self
            .account
            .as_deref()
            .is_some_and(|v| ctx.account() != Some(v))
        {
            return false;
        }
        if self
            .sender
            .as_deref()
            .is_some_and(|v| ctx.sender() != Some(v))
        {
            return false;
        }
        if self
            .reply_pin
            .as_deref()
            .is_some_and(|v| ctx.reply_pin() != Some(v))
        {
            return false;
        }
        self.required_tags.iter().all(|tag| ctx.has_tag(tag))
    }
}

/// Action taken when a Stage 1 [`Rule`] matches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RuleAction<A> {
    /// Immediately commit `A` (bypassing Stage 2–3) if `A` is in [`Admissible<A>`].
    Force(A),
    /// Remove `A` from further rule/scorer evaluation if `A` is in [`Admissible<A>`].
    Exclude(A),
    /// Add a finite log-odds prior shift for `A` during Stage 2 scoring.
    Boost {
        /// Destination action to shift.
        action: A,
        /// Additive log-odds adjustment (positive boosts, negative penalizes).
        delta: f64,
    },
}

/// Predicate function type used inside [`Rule`].
type RulePredicate<Ctx> = Box<dyn Fn(&Ctx) -> bool + Send + Sync>;

/// Priority-ordered deterministic routing rule.
///
/// Lower `priority` values run first; ties are broken lexicographically by `id`.
pub struct Rule<Ctx, A> {
    /// Stable rule identifier emitted in audit traces.
    pub id: String,
    /// Execution order (lower runs first).
    pub priority: i32,
    /// Human-readable rationale recorded when this rule fires.
    pub reason: String,
    /// Deterministic effect to apply when `predicate` returns `true`.
    pub effect: RuleAction<A>,
    predicate: RulePredicate<Ctx>,
}

impl<Ctx, A: fmt::Debug> fmt::Debug for Rule<Ctx, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rule")
            .field("id", &self.id)
            .field("priority", &self.priority)
            .field("reason", &self.reason)
            .field("effect", &self.effect)
            .finish_non_exhaustive()
    }
}

impl<Ctx, A> Rule<Ctx, A> {
    /// Builds a rule from an arbitrary caller-supplied predicate closure.
    pub fn new(
        id: impl Into<String>,
        priority: i32,
        reason: impl Into<String>,
        effect: RuleAction<A>,
        predicate: impl Fn(&Ctx) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self {
            id: id.into(),
            priority,
            reason: reason.into(),
            effect,
            predicate: Box::new(predicate),
        }
    }

    /// Builds a rule driven by a declarative [`AttributeMatcher`].
    pub fn from_attributes(
        id: impl Into<String>,
        priority: i32,
        reason: impl Into<String>,
        effect: RuleAction<A>,
        matcher: AttributeMatcher,
    ) -> Self
    where
        Ctx: RoutingAttributes + 'static,
    {
        Self::new(id, priority, reason, effect, move |ctx| {
            matcher.matches(ctx)
        })
    }

    /// Returns `true` when this rule's predicate matches `ctx`.
    pub fn matches(&self, ctx: &Ctx) -> bool {
        (self.predicate)(ctx)
    }
}

/// Audit record for a deterministic rule that immediately committed a destination.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleMatch<A> {
    /// Identifier of the rule that matched.
    pub rule_id: String,
    /// Priority of that rule.
    pub priority: i32,
    /// Rationale carried by that rule.
    pub reason: String,
    /// Action forced by that rule (guaranteed present in [`Admissible<A>`]).
    pub action: A,
}

/// Output of evaluating a [`RuleTable`] strictly inside [`Admissible<A>`].
#[derive(Clone, Debug, PartialEq)]
pub struct RuleEvaluation<A> {
    /// First admissible forced rule match, if any.
    pub forced: Option<RuleMatch<A>>,
    /// Rule IDs that attempted [`RuleAction::Force`] on an action pruned by Stage 0.
    pub blocked_forced_rules: Vec<String>,
    /// Actions removed by matching [`RuleAction::Exclude`] rules.
    pub excluded: Vec<A>,
    /// Additive log-odds boosts collected from matching [`RuleAction::Boost`] rules.
    pub boosts: Vec<(A, f64)>,
    /// Identifiers of all non-blocked matching rules that took effect.
    pub applied_rule_ids: Vec<String>,
}

/// Priority-ordered collection of deterministic Stage 1 [`Rule`]s.
pub struct RuleTable<Ctx, A> {
    rules: Vec<Rule<Ctx, A>>,
}

impl<Ctx, A> Default for RuleTable<Ctx, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Ctx, A: fmt::Debug> fmt::Debug for RuleTable<Ctx, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuleTable")
            .field("rules", &self.rules)
            .finish()
    }
}

impl<Ctx, A> RuleTable<Ctx, A> {
    /// Creates an empty rule table.
    pub fn new() -> Self {
        Self { rules: Vec::new() }
    }

    /// Inserts a rule while keeping evaluation order sorted by `(priority, id)`.
    pub fn add_rule(&mut self, rule: Rule<Ctx, A>) {
        self.rules.push(rule);
        self.rules
            .sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.id.cmp(&b.id)));
    }

    /// Builder variant of [`Self::add_rule`].
    #[must_use]
    pub fn with_rule(mut self, rule: Rule<Ctx, A>) -> Self {
        self.add_rule(rule);
        self
    }

    /// Returns `true` when a rule with identifier `id` is registered.
    pub fn contains_rule(&self, id: &str) -> bool {
        self.rules.iter().any(|rule| rule.id == id)
    }

    /// Removes and returns the rule with identifier `id`, if present.
    pub fn remove_rule(&mut self, id: &str) -> Option<Rule<Ctx, A>> {
        let index = self.rules.iter().position(|rule| rule.id == id)?;
        Some(self.rules.remove(index))
    }

    /// Inserts `rule`, replacing any rule that already carries the same identifier.
    ///
    /// Returns the replaced rule. Deterministic identifiers therefore make repeated learning
    /// idempotent: the table never holds two rules for the same key.
    pub fn upsert_rule(&mut self, rule: Rule<Ctx, A>) -> Option<Rule<Ctx, A>> {
        let replaced = self.remove_rule(&rule.id);
        self.add_rule(rule);
        replaced
    }

    /// Number of rules currently registered.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` when zero rules are registered.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Evaluates rules strictly within the Stage 0 [`Admissible<A>`] proof token.
    ///
    /// A matching [`RuleAction::Force`] returns immediately only if its target is admitted;
    /// otherwise its rule ID is logged in `blocked_forced_rules` and evaluation continues.
    pub fn evaluate(&self, ctx: &Ctx, admissible: &Admissible<A>) -> RuleEvaluation<A>
    where
        A: Clone + PartialEq,
    {
        let mut blocked_forced_rules = Vec::new();
        let mut excluded = Vec::new();
        let mut boosts = Vec::new();
        let mut applied_rule_ids = Vec::new();

        for rule in &self.rules {
            if !rule.matches(ctx) {
                continue;
            }
            match &rule.effect {
                RuleAction::Force(target) => {
                    if admissible.contains(target) && !excluded.contains(target) {
                        applied_rule_ids.push(rule.id.clone());
                        return RuleEvaluation {
                            forced: Some(RuleMatch {
                                rule_id: rule.id.clone(),
                                priority: rule.priority,
                                reason: rule.reason.clone(),
                                action: target.clone(),
                            }),
                            blocked_forced_rules,
                            excluded,
                            boosts,
                            applied_rule_ids,
                        };
                    }
                    blocked_forced_rules.push(rule.id.clone());
                }
                RuleAction::Exclude(target) => {
                    if admissible.contains(target) && !excluded.contains(target) {
                        excluded.push(target.clone());
                        applied_rule_ids.push(rule.id.clone());
                    }
                }
                RuleAction::Boost { action, delta } => {
                    if admissible.contains(action)
                        && !excluded.contains(action)
                        && delta.is_finite()
                    {
                        boosts.push((action.clone(), *delta));
                        applied_rule_ids.push(rule.id.clone());
                    }
                }
            }
        }

        RuleEvaluation {
            forced: None,
            blocked_forced_rules,
            excluded,
            boosts,
            applied_rule_ids,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{Candidate, Integrity, Secrecy, SinkClearance, TrustLabel, TrustLattice};

    struct Event {
        source: &'static str,
        channel: &'static str,
        account: &'static str,
        sender: &'static str,
        reply_pin: Option<&'static str>,
        tags: Vec<&'static str>,
    }

    impl RoutingAttributes for Event {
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
        fn reply_pin(&self) -> Option<&str> {
            self.reply_pin
        }
        fn has_tag(&self, tag: &str) -> bool {
            self.tags.contains(&tag)
        }
    }

    #[test]
    fn attribute_matcher_checks_all_fields_and_rejects_empty() {
        let ev = Event {
            source: "slack",
            channel: "eng-alerts",
            account: "work",
            sender: "bot@ops",
            reply_pin: Some("thread-42"),
            tags: vec!["pager", "sev1"],
        };
        assert!(!AttributeMatcher::new().matches(&ev));

        let matching = AttributeMatcher::new()
            .with_source("slack")
            .with_channel("eng-alerts")
            .with_account("work")
            .with_sender("bot@ops")
            .with_reply_pin("thread-42")
            .with_tag("pager")
            .with_tag("sev1");
        assert!(matching.matches(&ev));

        let wrong_tag = matching.with_tag("billing");
        assert!(!wrong_tag.matches(&ev));
    }

    #[test]
    fn priority_order_and_privacy_block_on_forced_rule() {
        let lattice = TrustLattice::new();
        let label = TrustLabel::new(
            Secrecy::PersonalPrivate,
            Integrity::OwnerTrusted,
            ["owner"],
            false,
        );
        let admitted = lattice.admit(
            &label,
            vec![
                Candidate {
                    action: "local",
                    clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
                },
                Candidate {
                    action: "cloud-slack",
                    clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
                },
            ],
            0,
        );

        let ev = Event {
            source: "whatsapp",
            channel: "dm",
            account: "personal",
            sender: "family",
            reply_pin: None,
            tags: vec!["urgent"],
        };

        let table = RuleTable::new()
            .with_rule(Rule::from_attributes(
                "r-cloud-high",
                1,
                "urgent rule tries cloud",
                RuleAction::Force("cloud-slack"),
                AttributeMatcher::new().with_tag("urgent"),
            ))
            .with_rule(Rule::from_attributes(
                "r-local-fallback",
                10,
                "keep personal local",
                RuleAction::Force("local"),
                AttributeMatcher::new().with_source("whatsapp"),
            ));

        let eval = table.evaluate(&ev, &admitted);
        assert_eq!(eval.blocked_forced_rules, vec!["r-cloud-high".to_string()]);
        assert_eq!(eval.forced.unwrap().action, "local");
    }

    #[test]
    fn exclude_and_boost_respect_admissible_set() {
        let lattice = TrustLattice::new();
        let label = TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true);
        let admitted = lattice.admit(
            &label,
            vec![
                Candidate {
                    action: "a",
                    clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
                },
                Candidate {
                    action: "b",
                    clearance: SinkClearance::new(Secrecy::Internal, true, "owner"),
                },
            ],
            0,
        );
        let ev = Event {
            source: "email",
            channel: "inbox",
            account: "work",
            sender: "vendor@example",
            reply_pin: None,
            tags: vec!["invoice"],
        };

        let table = RuleTable::new()
            .with_rule(Rule::from_attributes(
                "r-ex",
                1,
                "drop a",
                RuleAction::Exclude("a"),
                AttributeMatcher::new().with_tag("invoice"),
            ))
            .with_rule(Rule::from_attributes(
                "r-boost-a",
                2,
                "ignored because a excluded",
                RuleAction::Boost {
                    action: "a",
                    delta: 2.0,
                },
                AttributeMatcher::new().with_tag("invoice"),
            ))
            .with_rule(Rule::from_attributes(
                "r-boost-b",
                3,
                "prefer b",
                RuleAction::Boost {
                    action: "b",
                    delta: 0.5,
                },
                AttributeMatcher::new().with_tag("invoice"),
            ))
            .with_rule(Rule::from_attributes(
                "r-nan",
                4,
                "non-finite ignored",
                RuleAction::Boost {
                    action: "b",
                    delta: f64::NAN,
                },
                AttributeMatcher::new().with_tag("invoice"),
            ));

        let eval = table.evaluate(&ev, &admitted);
        assert_eq!(eval.forced, None);
        assert_eq!(eval.excluded, vec!["a"]);
        assert_eq!(eval.boosts, vec![("b", 0.5)]);
    }
}
