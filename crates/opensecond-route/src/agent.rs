//! Agent-level routing: send a request straight to one teammate inside one Space.
//!
//! An assistant often hosts many narrow teammates (a bill-dispute agent, an invoice chaser, a
//! travel planner), each living in exactly one Space. Routing to them adds two walls on top of the
//! Stage 0 [`TrustLattice`]:
//!
//! - **Space wall:** an [`AgentProfile`] belongs to one [`SpaceId`]. [`AgentRoster::in_space`]
//!   never turns an agent from another Space into a [`Candidate`], so no rule, scorer, tier, or
//!   fallback can ever see it.
//! - **Label wall:** an agent's [`SinkClearance`] still goes through [`TrustLattice::check_flow`].
//!   A cloud-hosted agent can never receive a local-only request.
//!
//! [`AgentTarget`] is the proof that both walls were checked for one directly addressed agent.
//! Like [`Admissible`](crate::Admissible) it has private fields and no `Deserialize`.
//!
//! The second half of the module turns a user's once-only answer into a deterministic Stage 1
//! [`Rule`]: [`AskOncePrompt`] carries the offered agents and the chat or sender key,
//! [`AskOncePrompt::learn`] accepts only an offered pick, and [`LearnedBinding::into_rule`]
//! builds a [`RuleAction::Force`] rule that fires only inside the same Space and the same
//! [`TrustScope`]. Its identifier is derived from the key, so learning twice replaces rather than
//! duplicates.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::lattice::{
    Candidate, DeclassificationRecord, FlowVerdict, PruneReason, Secrecy, SinkClearance,
    TrustLabel, TrustLattice,
};
use crate::rules::{AttributeMatcher, RoutingAttributes, Rule, RuleAction, RuleTable};

/// Default Stage 1 priority of a learned binding rule.
///
/// Lower than typical host override rules (which run first) but still deterministic.
pub const LEARNED_RULE_PRIORITY: i32 = 100;

/// Opaque identifier of a Space: the hard boundary an agent lives in.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpaceId(String);

impl SpaceId {
    /// Wraps a host-defined Space identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the identifier as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SpaceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The part of a [`TrustLabel`] a learned binding is scoped to.
///
/// A binding learned for a `PersonalPrivate`, local-only chat never fires once that chat's label
/// changes, so a pick made under one privacy regime is never replayed under another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrustScope {
    /// Secrecy level of the request.
    pub secrecy: Secrecy,
    /// Whether the request allowed cloud egress.
    pub cloud_allowed: bool,
}

impl TrustScope {
    /// Extracts the scope of `label`.
    pub fn of<P: Ord>(label: &TrustLabel<P>) -> Self {
        Self {
            secrecy: label.secrecy,
            cloud_allowed: label.cloud_allowed,
        }
    }
}

/// Context capability required by agent routing and learned binding rules.
///
/// Both methods fail closed: a context that cannot name its Space or trust scope never matches a
/// learned rule.
pub trait AgentRoutingContext: RoutingAttributes {
    /// Space the request was received in.
    fn space(&self) -> Option<&SpaceId>;

    /// Trust scope of the request's [`TrustLabel`].
    fn trust_scope(&self) -> Option<TrustScope>;
}

/// A routable teammate: one agent, one Space, one sink clearance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentProfile<A, P: Ord = String> {
    /// Caller-defined agent identifier (the routing action).
    pub agent: A,
    /// Human-readable name shown when asking the user to pick.
    pub display_name: String,
    /// Space this agent lives in. It is never offered outside this Space.
    pub space: SpaceId,
    /// Where the agent runs and who can see its work, checked by Stage 0.
    pub clearance: SinkClearance<P>,
}

impl<A, P: Ord> AgentProfile<A, P> {
    /// Builds a profile.
    pub fn new(
        agent: A,
        display_name: impl Into<String>,
        space: SpaceId,
        clearance: SinkClearance<P>,
    ) -> Self {
        Self {
            agent,
            display_name: display_name.into(),
            space,
            clearance,
        }
    }

    /// Converts the profile into a Stage 0 [`Candidate`].
    pub fn candidate(&self) -> Candidate<A, P>
    where
        A: Clone,
        P: Clone,
    {
        Candidate {
            action: self.agent.clone(),
            clearance: self.clearance.clone(),
        }
    }
}

/// Candidates for one Space, with the agents the Space wall kept out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceCandidates<A, P: Ord = String> {
    /// Agents of the requested Space, ready for [`TrustLattice::admit`].
    pub candidates: Vec<Candidate<A, P>>,
    /// Agents that live in another Space (audit only; never routable).
    pub cross_space: Vec<A>,
}

/// Why a directly addressed agent was refused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum AgentRefusal<A: fmt::Debug> {
    /// The roster holds no agent with this identifier.
    #[error("unknown agent {0:?}")]
    UnknownAgent(A),
    /// The agent lives in another Space.
    #[error("agent {agent:?} lives in Space {agent_space}, not {request_space}")]
    CrossSpace {
        /// The addressed agent.
        agent: A,
        /// Space the agent lives in.
        agent_space: SpaceId,
        /// Space the request came from.
        request_space: SpaceId,
    },
    /// Stage 0 refused the flow from the request label to the agent's sink.
    #[error("agent {agent:?} refused by the trust lattice: {reason:?}")]
    Privacy {
        /// The addressed agent.
        agent: A,
        /// First lattice constraint violated.
        reason: PruneReason,
    },
}

/// Proof that one directly addressed agent passed both the Space wall and Stage 0.
///
/// Only [`AgentRoster::target`] constructs it:
///
/// ```compile_fail
/// use opensecond_route::{AgentTarget, SpaceId};
///
/// let forged = AgentTarget {
///     agent: "cloud-agent",
///     space: SpaceId::new("other"),
///     declassification: None,
/// };
/// # let _ = forged;
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AgentTarget<A> {
    agent: A,
    space: SpaceId,
    declassification: Option<DeclassificationRecord>,
}

impl<A> AgentTarget<A> {
    /// The admitted agent.
    pub fn agent(&self) -> &A {
        &self.agent
    }

    /// The Space the agent and the request share.
    pub fn space(&self) -> &SpaceId {
        &self.space
    }

    /// The declassification grant exercised to admit the agent, if any.
    pub fn declassification(&self) -> Option<&DeclassificationRecord> {
        self.declassification.as_ref()
    }

    /// Consumes the proof and returns the agent.
    pub fn into_agent(self) -> A {
        self.agent
    }
}

/// Registry of every agent the host can route to, across all Spaces.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRoster<A, P: Ord = String> {
    profiles: Vec<AgentProfile<A, P>>,
}

impl<A, P: Ord> Default for AgentRoster<A, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A, P: Ord> AgentRoster<A, P> {
    /// Creates an empty roster.
    pub fn new() -> Self {
        Self {
            profiles: Vec::new(),
        }
    }

    /// Adds `profile`, replacing any profile with the same agent identifier.
    pub fn upsert(&mut self, profile: AgentProfile<A, P>)
    where
        A: PartialEq,
    {
        self.profiles.retain(|p| p.agent != profile.agent);
        self.profiles.push(profile);
    }

    /// Builder variant of [`Self::upsert`].
    #[must_use]
    pub fn with_agent(mut self, profile: AgentProfile<A, P>) -> Self
    where
        A: PartialEq,
    {
        self.upsert(profile);
        self
    }

    /// Every registered profile, in insertion order.
    pub fn profiles(&self) -> &[AgentProfile<A, P>] {
        &self.profiles
    }

    /// Looks up the profile of `agent`.
    pub fn get(&self, agent: &A) -> Option<&AgentProfile<A, P>>
    where
        A: PartialEq,
    {
        self.profiles.iter().find(|p| &p.agent == agent)
    }

    /// Display name of `agent`, if registered.
    pub fn display_name(&self, agent: &A) -> Option<&str>
    where
        A: PartialEq,
    {
        self.get(agent).map(|p| p.display_name.as_str())
    }

    /// Splits the roster at the Space wall: agents of `space` become candidates, every other
    /// agent is only listed for audit.
    pub fn in_space(&self, space: &SpaceId) -> SpaceCandidates<A, P>
    where
        A: Clone,
        P: Clone,
    {
        let mut candidates = Vec::new();
        let mut cross_space = Vec::new();
        for profile in &self.profiles {
            if &profile.space == space {
                candidates.push(profile.candidate());
            } else {
                cross_space.push(profile.agent.clone());
            }
        }
        SpaceCandidates {
            candidates,
            cross_space,
        }
    }

    /// Checks one directly addressed agent against the Space wall, then Stage 0.
    ///
    /// # Errors
    ///
    /// Returns [`AgentRefusal`] when the agent is unknown, lives in another Space, or its sink
    /// clearance does not admit `label`.
    pub fn target(
        &self,
        lattice: &TrustLattice<P>,
        label: &TrustLabel<P>,
        space: &SpaceId,
        agent: &A,
        now_ms: i64,
    ) -> Result<AgentTarget<A>, AgentRefusal<A>>
    where
        A: Clone + PartialEq + fmt::Debug,
    {
        let Some(profile) = self.get(agent) else {
            return Err(AgentRefusal::UnknownAgent(agent.clone()));
        };
        if &profile.space != space {
            return Err(AgentRefusal::CrossSpace {
                agent: agent.clone(),
                agent_space: profile.space.clone(),
                request_space: space.clone(),
            });
        }
        let declassification = match lattice.check_flow(label, &profile.clearance, now_ms) {
            FlowVerdict::Allowed => None,
            FlowVerdict::AllowedByDeclassification(record) => Some(record),
            FlowVerdict::Denied(reason) => {
                return Err(AgentRefusal::Privacy {
                    agent: agent.clone(),
                    reason,
                });
            }
        };
        Ok(AgentTarget {
            agent: agent.clone(),
            space: space.clone(),
            declassification,
        })
    }
}

/// What a learned binding is keyed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindingScope {
    /// One conversation: source, account and channel.
    Chat,
    /// One sender on one source and account, across conversations.
    Sender,
}

/// Structured key a learned binding matches on.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BindingKey {
    /// Whether the key names a chat or a sender.
    pub scope: BindingScope,
    /// Transport the request came from.
    pub source: String,
    /// Account on that transport, when the context exposes one.
    pub account: Option<String>,
    /// Channel identifier (for [`BindingScope::Chat`]) or sender (for [`BindingScope::Sender`]).
    pub subject: String,
}

impl BindingKey {
    /// Derives a key from `ctx`, or `None` when the context lacks a source or the subject field.
    pub fn from_context<Ctx: RoutingAttributes + ?Sized>(
        scope: BindingScope,
        ctx: &Ctx,
    ) -> Option<Self> {
        let source = ctx.source()?.to_string();
        let subject = match scope {
            BindingScope::Chat => ctx.channel()?,
            BindingScope::Sender => ctx.sender()?,
        }
        .to_string();
        Some(Self {
            scope,
            source,
            account: ctx.account().map(str::to_string),
            subject,
        })
    }

    /// Structured matcher equivalent to this key.
    pub fn matcher(&self) -> AttributeMatcher {
        let mut matcher = AttributeMatcher::new().with_source(self.source.clone());
        if let Some(account) = &self.account {
            matcher = matcher.with_account(account.clone());
        }
        match self.scope {
            BindingScope::Chat => matcher.with_channel(self.subject.clone()),
            BindingScope::Sender => matcher.with_sender(self.subject.clone()),
        }
    }
}

/// Why a once-only pick could not be learned.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LearnError {
    /// The prompt carried no chat or sender key, so nothing deterministic can be bound.
    #[error("the request exposed no chat or sender key to bind")]
    NoBindingKey,
    /// The picked agent was not among the offered (Space- and label-cleared) options.
    #[error("the picked agent was not one of the offered options")]
    NotOffered,
}

/// Payload for asking the user once which agent should handle a conversation.
///
/// Only agents that passed the Space wall and Stage 0 are offered.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskOncePrompt<A> {
    /// Space the request came from.
    pub space: SpaceId,
    /// Trust scope of the request.
    pub trust: TrustScope,
    /// Chat or sender key the answer will bind, when the context exposed one.
    pub key: Option<BindingKey>,
    /// Admissible agents to offer, best guess first.
    pub options: Vec<A>,
}

impl<A> AskOncePrompt<A> {
    /// Turns the user's pick into a [`LearnedBinding`].
    ///
    /// # Errors
    ///
    /// Returns [`LearnError::NotOffered`] when `pick` is not one of [`Self::options`], and
    /// [`LearnError::NoBindingKey`] when the prompt carries no key.
    pub fn learn(&self, pick: A) -> Result<LearnedBinding<A>, LearnError>
    where
        A: PartialEq,
    {
        if !self.options.contains(&pick) {
            return Err(LearnError::NotOffered);
        }
        let key = self.key.clone().ok_or(LearnError::NoBindingKey)?;
        Ok(LearnedBinding {
            space: self.space.clone(),
            trust: self.trust,
            key,
            agent: pick,
            priority: LEARNED_RULE_PRIORITY,
        })
    }

    /// Deterministic identifier the learned rule would carry, if a key is present.
    ///
    /// A host can check [`RuleTable::contains_rule`] with it to make sure it never asks twice.
    pub fn rule_id(&self) -> Option<String> {
        self.key
            .as_ref()
            .map(|key| learned_rule_id(&self.space, self.trust, key))
    }
}

/// A user's once-only pick, persisted by the host and replayed as a Stage 1 rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnedBinding<A> {
    /// Space the binding is confined to.
    pub space: SpaceId,
    /// Trust scope the binding is confined to.
    pub trust: TrustScope,
    /// Chat or sender the binding matches.
    pub key: BindingKey,
    /// Agent the user picked.
    pub agent: A,
    /// Stage 1 priority of the resulting rule.
    pub priority: i32,
}

impl<A> LearnedBinding<A> {
    /// Overrides the Stage 1 priority (default [`LEARNED_RULE_PRIORITY`]).
    #[must_use]
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Deterministic rule identifier: the same Space, scope and key always give the same id.
    pub fn rule_id(&self) -> String {
        learned_rule_id(&self.space, self.trust, &self.key)
    }

    /// Builds the Stage 1 [`RuleAction::Force`] rule.
    ///
    /// The rule matches only when the context's Space and trust scope equal the binding's and the
    /// key's attributes match. As with every rule, the forced agent is still discarded unless
    /// Stage 0 admitted it.
    pub fn into_rule<Ctx>(self) -> Rule<Ctx, A>
    where
        Ctx: AgentRoutingContext + 'static,
    {
        let id = self.rule_id();
        let reason = format!(
            "learned once-only pick for {:?} {} in Space {}",
            self.key.scope, self.key.subject, self.space
        );
        let matcher = self.key.matcher();
        let space = self.space;
        let trust = self.trust;
        Rule::new(
            id,
            self.priority,
            reason,
            RuleAction::Force(self.agent),
            move |ctx: &Ctx| {
                ctx.space() == Some(&space)
                    && ctx.trust_scope() == Some(trust)
                    && matcher.matches(ctx)
            },
        )
    }
}

impl<Ctx, A> RuleTable<Ctx, A>
where
    Ctx: AgentRoutingContext + 'static,
{
    /// Saves a learned binding as a Stage 1 rule, replacing any earlier pick for the same key.
    ///
    /// Returns `true` when an earlier binding for the same key was replaced.
    pub fn learn_binding(&mut self, binding: LearnedBinding<A>) -> bool {
        self.upsert_rule(binding.into_rule()).is_some()
    }
}

fn learned_rule_id(space: &SpaceId, trust: TrustScope, key: &BindingKey) -> String {
    let scope = match key.scope {
        BindingScope::Chat => "chat",
        BindingScope::Sender => "sender",
    };
    let cloud = if trust.cloud_allowed {
        "cloud"
    } else {
        "local"
    };
    format!(
        "learned:{space}:{secrecy:?}:{cloud}:{scope}:{source}:{account}:{subject}",
        secrecy = trust.secrecy,
        source = key.source,
        account = key.account.as_deref().unwrap_or("-"),
        subject = key.subject,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{Integrity, Secrecy};

    #[derive(Clone)]
    struct Msg {
        space: SpaceId,
        trust: TrustScope,
        source: &'static str,
        channel: &'static str,
        sender: &'static str,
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

    fn local_label() -> TrustLabel<&'static str> {
        TrustLabel::new(
            Secrecy::PersonalPrivate,
            Integrity::OwnerTrusted,
            ["owner"],
            false,
        )
    }

    fn roster() -> AgentRoster<&'static str, &'static str> {
        AgentRoster::new()
            .with_agent(AgentProfile::new(
                "bill-fighter",
                "Medical Bill Fighter",
                SpaceId::new("health"),
                SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
            ))
            .with_agent(AgentProfile::new(
                "cloud-summarizer",
                "Cloud Summarizer",
                SpaceId::new("health"),
                SinkClearance::new(Secrecy::PersonalPrivate, true, "owner"),
            ))
            .with_agent(AgentProfile::new(
                "invoice-chaser",
                "Invoice Chaser",
                SpaceId::new("business"),
                SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
            ))
    }

    #[test]
    fn in_space_never_lists_other_spaces_as_candidates() {
        let split = roster().in_space(&SpaceId::new("health"));
        let actions: Vec<_> = split.candidates.iter().map(|c| c.action).collect();
        assert_eq!(actions, vec!["bill-fighter", "cloud-summarizer"]);
        assert_eq!(split.cross_space, vec!["invoice-chaser"]);
    }

    #[test]
    fn direct_target_checks_space_then_lattice() {
        let roster = roster();
        let lattice = TrustLattice::new();
        let label = local_label();
        let health = SpaceId::new("health");

        let ok = roster
            .target(&lattice, &label, &health, &"bill-fighter", 0)
            .unwrap();
        assert_eq!(ok.agent(), &"bill-fighter");
        assert_eq!(ok.space(), &health);

        assert_eq!(
            roster.target(&lattice, &label, &health, &"invoice-chaser", 0),
            Err(AgentRefusal::CrossSpace {
                agent: "invoice-chaser",
                agent_space: SpaceId::new("business"),
                request_space: health.clone(),
            })
        );
        assert_eq!(
            roster.target(&lattice, &label, &health, &"cloud-summarizer", 0),
            Err(AgentRefusal::Privacy {
                agent: "cloud-summarizer",
                reason: PruneReason::CloudEgressForbidden,
            })
        );
        assert_eq!(
            roster.target(&lattice, &label, &health, &"ghost", 0),
            Err(AgentRefusal::UnknownAgent("ghost"))
        );
    }

    #[test]
    fn upsert_replaces_profile_with_same_agent() {
        let mut roster = roster();
        roster.upsert(AgentProfile::new(
            "invoice-chaser",
            "Invoice Chaser v2",
            SpaceId::new("business"),
            SinkClearance::new(Secrecy::Confidential, false, "owner"),
        ));
        assert_eq!(roster.profiles().len(), 3);
        assert_eq!(
            roster.display_name(&"invoice-chaser"),
            Some("Invoice Chaser v2")
        );
    }

    #[test]
    fn learning_rejects_unoffered_picks_and_missing_keys() {
        let prompt = AskOncePrompt {
            space: SpaceId::new("health"),
            trust: TrustScope::of(&local_label()),
            key: None,
            options: vec!["bill-fighter"],
        };
        assert_eq!(prompt.learn("invoice-chaser"), Err(LearnError::NotOffered));
        assert_eq!(prompt.learn("bill-fighter"), Err(LearnError::NoBindingKey));
        assert_eq!(prompt.rule_id(), None);
    }

    #[test]
    fn learned_rule_is_scoped_to_space_trust_and_key_and_idempotent() {
        let health = SpaceId::new("health");
        let trust = TrustScope::of(&local_label());
        let msg = Msg {
            space: health.clone(),
            trust,
            source: "whatsapp",
            channel: "chat-7",
            sender: "clinic",
        };
        let prompt = AskOncePrompt {
            space: health.clone(),
            trust,
            key: BindingKey::from_context(BindingScope::Chat, &msg),
            options: vec!["bill-fighter"],
        };
        let binding = prompt.learn("bill-fighter").unwrap();
        assert_eq!(Some(binding.rule_id()), prompt.rule_id());

        let rule: Rule<Msg, &'static str> = binding.clone().into_rule();
        assert!(rule.matches(&msg));

        let other_chat = Msg {
            channel: "chat-8",
            ..msg.clone()
        };
        assert!(!rule.matches(&other_chat));

        let other_space = Msg {
            space: SpaceId::new("business"),
            ..msg.clone()
        };
        assert!(!rule.matches(&other_space));

        let relabeled = Msg {
            trust: TrustScope {
                secrecy: Secrecy::Internal,
                cloud_allowed: true,
            },
            ..msg.clone()
        };
        assert!(!rule.matches(&relabeled));

        let mut table: RuleTable<Msg, &'static str> = RuleTable::new();
        assert!(!table.learn_binding(binding.clone()));
        assert!(table.learn_binding(binding.clone()));
        assert_eq!(table.len(), 1);
        assert!(table.contains_rule(&binding.rule_id()));
    }
}
