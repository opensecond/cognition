//! Step 1 of the reading tour: what one node of the tree is.
//!
//! A **Space** is a container for people, agents and conversations. A **Scope** is one
//! conversation inside a Space. Every Scope has a **lifetime**:
//!
//! - an **ongoing** Scope (a *Channel*) has no end and sits directly under its Space. Channels
//!   are flat: a Channel never nests under another Channel;
//! - a **bounded** Scope exists to finish something. It always has a parent Scope in the same
//!   Space and may branch from an *anchor* message there. It is a [`BoundedKind::Thread`] (a reply
//!   thread with no task) or a [`BoundedKind::Task`]. A Task whose parent is a Task is a
//!   *Subtask*.
//!
//! The crate is generic over the host's ids: `Sp` for a Space, `Sc` for a Scope and `M` for an
//! anchor message. Nothing here knows about people, databases or clocks.

use serde::{Deserialize, Serialize};

/// Where a Scope hangs: directly under its Space, or under another Scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Parent<Sc> {
    /// Directly under the Scope's own Space (every ongoing Scope).
    Space,
    /// Under another Scope of the same Space (every bounded Scope).
    Scope(Sc),
}

impl<Sc> Parent<Sc> {
    /// The parent Scope, if the parent is a Scope.
    #[must_use]
    pub const fn scope(&self) -> Option<&Sc> {
        match self {
            Self::Space => None,
            Self::Scope(scope) => Some(scope),
        }
    }
}

/// What a bounded Scope exists to finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundedKind {
    /// A reply thread with no task behind it.
    Thread,
    /// A task's conversation. A Task under a Task is a Subtask.
    Task,
}

/// Whether a Scope has an end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lifetime {
    /// No end: a Channel, directly under its Space.
    Ongoing,
    /// Exists to finish something: a Thread or a Task, under a parent Scope.
    Bounded(BoundedKind),
}

impl Lifetime {
    /// Whether this is [`Lifetime::Ongoing`].
    #[must_use]
    pub const fn is_ongoing(self) -> bool {
        matches!(self, Self::Ongoing)
    }

    /// Whether this is [`Lifetime::Bounded`].
    #[must_use]
    pub const fn is_bounded(self) -> bool {
        matches!(self, Self::Bounded(_))
    }
}

/// One Scope as the tree sees it: its id, Space, parent, lifetime and anchor.
///
/// `M` is the host's message id type, used only for the anchor. It defaults to `u64`, so most
/// hosts write `ScopeNode<Sp, Sc>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeNode<Sp, Sc, M = u64> {
    /// The Scope's id.
    pub id: Sc,
    /// The Space the Scope belongs to.
    pub space: Sp,
    /// Where the Scope hangs.
    pub parent: Parent<Sc>,
    /// Ongoing (a Channel) or bounded (a Thread or a Task).
    pub lifetime: Lifetime,
    /// The message in the parent Scope this bounded Scope branched from, if any.
    pub anchor: Option<M>,
}

impl<Sp, Sc, M> ScopeNode<Sp, Sc, M> {
    /// An ongoing Scope (a Channel) directly under `space`.
    #[must_use]
    pub const fn channel(id: Sc, space: Sp) -> Self {
        Self {
            id,
            space,
            parent: Parent::Space,
            lifetime: Lifetime::Ongoing,
            anchor: None,
        }
    }

    /// A bounded Scope of `kind` under the Scope `parent` in `space`.
    #[must_use]
    pub const fn bounded(id: Sc, space: Sp, parent: Sc, kind: BoundedKind) -> Self {
        Self {
            id,
            space,
            parent: Parent::Scope(parent),
            lifetime: Lifetime::Bounded(kind),
            anchor: None,
        }
    }

    /// A reply Thread under `parent`.
    #[must_use]
    pub const fn thread(id: Sc, space: Sp, parent: Sc) -> Self {
        Self::bounded(id, space, parent, BoundedKind::Thread)
    }

    /// A Task's conversation under `parent`.
    #[must_use]
    pub const fn task(id: Sc, space: Sp, parent: Sc) -> Self {
        Self::bounded(id, space, parent, BoundedKind::Task)
    }

    /// The same node, branching from the message `anchor` in its parent.
    #[must_use]
    pub fn with_anchor(mut self, anchor: M) -> Self {
        self.anchor = Some(anchor);
        self
    }

    /// Whether the Scope is ongoing (a Channel).
    #[must_use]
    pub const fn is_ongoing(&self) -> bool {
        self.lifetime.is_ongoing()
    }

    /// Whether the Scope is bounded (a Thread or a Task).
    #[must_use]
    pub const fn is_bounded(&self) -> bool {
        self.lifetime.is_bounded()
    }

    /// Whether the Scope is a Task (or a Subtask).
    #[must_use]
    pub const fn is_task(&self) -> bool {
        matches!(self.lifetime, Lifetime::Bounded(BoundedKind::Task))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_set_parent_and_lifetime() {
        let channel: ScopeNode<&str, u32> = ScopeNode::channel(1, "personal");
        assert_eq!(channel.parent, Parent::Space);
        assert!(channel.is_ongoing());
        assert!(!channel.is_bounded());
        assert!(!channel.is_task());

        let thread: ScopeNode<&str, u32> = ScopeNode::thread(2, "personal", 1).with_anchor(7);
        assert_eq!(thread.parent.scope(), Some(&1));
        assert_eq!(thread.anchor, Some(7));
        assert!(thread.is_bounded());
        assert!(!thread.is_task());

        let task: ScopeNode<&str, u32> = ScopeNode::task(3, "personal", 2);
        assert!(task.is_task());
        assert_eq!(task.lifetime, Lifetime::Bounded(BoundedKind::Task));
        assert_eq!(Parent::<u32>::Space.scope(), None);
    }

    #[test]
    fn nodes_round_trip_through_json() {
        let node: ScopeNode<String, u32> = ScopeNode::task(9, "team".to_owned(), 4).with_anchor(11);
        let json = serde_json::to_string(&node).unwrap();
        assert!(json.contains("\"bounded\":\"task\""));
        let back: ScopeNode<String, u32> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, node);
    }
}
