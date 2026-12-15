//! Step 4 of the reading tour: typed sideways links between Scopes.
//!
//! The tree says who is above whom. Work also crosses the tree: a Task in one Channel waits on a
//! Task in another, or a decision in one Channel matters to another. A **link** records that,
//! with one of three kinds:
//!
//! | Kind | Meaning | Wakes |
//! | --- | --- | --- |
//! | `depends_on` | `from` waits on `to`'s outcome | `to`'s roll-ups wake `from` |
//! | `informs` | `from`'s outcomes matter to `to` | `from`'s roll-ups wake `to` |
//! | `relates_to` | the two share context through their Cards | nobody |
//!
//! `depends_on` links must stay acyclic (two Scopes waiting on each other would wait forever).
//! `relates_to` is symmetric, so its endpoints are stored in sorted order.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::tree::ScopeTree;

/// Maximum length of a link's note in Unicode scalar values.
pub const LINK_NOTE_MAX_CHARS: usize = 500;

/// The kind of a sideways link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    /// `from` waits on `to`'s outcome; `to`'s roll-ups wake `from`.
    DependsOn,
    /// `from`'s outcomes matter to `to`; `from`'s roll-ups wake `to`.
    Informs,
    /// `from` and `to` share context through their Cards without waking each other.
    RelatesTo,
}

impl LinkKind {
    /// Wire name of the kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DependsOn => "depends_on",
            Self::Informs => "informs",
            Self::RelatesTo => "relates_to",
        }
    }

    /// Parses a wire name, ignoring surrounding whitespace.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "depends_on" => Some(Self::DependsOn),
            "informs" => Some(Self::Informs),
            "relates_to" => Some(Self::RelatesTo),
            _ => None,
        }
    }

    /// Whether the link has no direction, so its endpoints are stored as `(min, max)`.
    #[must_use]
    pub const fn is_symmetric(self) -> bool {
        matches!(self, Self::RelatesTo)
    }

    /// Order in which linked Cards are packed into context: blockers first.
    pub(crate) const fn priority(self) -> u8 {
        match self {
            Self::DependsOn => 0,
            Self::Informs => 1,
            Self::RelatesTo => 2,
        }
    }
}

impl fmt::Display for LinkKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Anything the tree can read as a link: a stored row, a [`ScopeLink`], or a
/// `(from, to, kind)` tuple. Hosts implement it for their own link rows, so no copy is needed.
pub trait LinkEdge<Sc> {
    /// The Scope the link starts at.
    fn source(&self) -> &Sc;
    /// The Scope the link points to.
    fn target(&self) -> &Sc;
    /// The kind of link.
    fn kind(&self) -> LinkKind;
}

impl<Sc> LinkEdge<Sc> for (Sc, Sc, LinkKind) {
    fn source(&self) -> &Sc {
        &self.0
    }

    fn target(&self) -> &Sc {
        &self.1
    }

    fn kind(&self) -> LinkKind {
        self.2
    }
}

/// A validated link, ready to store, with sorted endpoints for [`LinkKind::RelatesTo`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeLink<Sc> {
    /// Where the link starts.
    pub from: Sc,
    /// Where the link points.
    pub to: Sc,
    /// The kind of link.
    pub kind: LinkKind,
    /// A short trimmed note saying why, if any.
    pub note: Option<String>,
}

impl<Sc> LinkEdge<Sc> for ScopeLink<Sc> {
    fn source(&self) -> &Sc {
        &self.from
    }

    fn target(&self) -> &Sc {
        &self.to
    }

    fn kind(&self) -> LinkKind {
        self.kind
    }
}

/// Why a proposed link was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LinkRefusal<Sc> {
    /// A Scope cannot link to itself.
    #[error("scope {0} cannot link to itself")]
    SelfLink(Sc),
    /// An endpoint is not in the tree.
    #[error("scope {0} does not exist")]
    MissingScope(Sc),
    /// The note is longer than [`LINK_NOTE_MAX_CHARS`].
    #[error("link note has {len} characters, maximum is {max}")]
    NoteTooLong {
        /// Its length in characters.
        len: usize,
        /// The limit.
        max: usize,
    },
    /// `from depends_on to` would close a dependency cycle.
    #[error("link {from} depends_on {to} would create a dependency cycle")]
    DependencyCycle {
        /// The waiting Scope.
        from: Sc,
        /// The Scope it would wait on.
        to: Sc,
    },
}

impl<Sp: Ord + Clone, Sc: Ord + Clone, M> ScopeTree<Sp, Sc, M> {
    /// Validates a link from `from` to `to` against the links that already exist.
    ///
    /// Checks, in order: no self link, both endpoints exist, the note fits, and a new
    /// `depends_on` does not close a cycle. A blank note is dropped. Links may cross Spaces:
    /// whether a person may see both ends is the host's access check, not the tree's.
    ///
    /// # Errors
    ///
    /// Returns the first [`LinkRefusal`] the link breaks.
    pub fn validate_link<L: LinkEdge<Sc>>(
        &self,
        from: &Sc,
        to: &Sc,
        kind: LinkKind,
        note: Option<&str>,
        existing: &[L],
    ) -> Result<ScopeLink<Sc>, LinkRefusal<Sc>> {
        if from == to {
            return Err(LinkRefusal::SelfLink(from.clone()));
        }
        for end in [from, to] {
            if !self.contains(end) {
                return Err(LinkRefusal::MissingScope(end.clone()));
            }
        }
        let note = match note.map(str::trim).filter(|s| !s.is_empty()) {
            Some(trimmed) => {
                let len = trimmed.chars().count();
                if len > LINK_NOTE_MAX_CHARS {
                    return Err(LinkRefusal::NoteTooLong {
                        len,
                        max: LINK_NOTE_MAX_CHARS,
                    });
                }
                Some(trimmed.to_owned())
            }
            None => None,
        };
        if kind == LinkKind::DependsOn && depends_on_reaches(existing, to, from) {
            return Err(LinkRefusal::DependencyCycle {
                from: from.clone(),
                to: to.clone(),
            });
        }
        let (from, to) = if kind.is_symmetric() && from > to {
            (to, from)
        } else {
            (from, to)
        };
        Ok(ScopeLink {
            from: from.clone(),
            to: to.clone(),
            kind,
            note,
        })
    }
}

/// Whether `goal` can be reached from `start` by following `depends_on` links.
pub fn depends_on_reaches<Sc: Ord + Clone, L: LinkEdge<Sc>>(
    existing: &[L],
    start: &Sc,
    goal: &Sc,
) -> bool {
    if start == goal {
        return true;
    }
    let mut visited = BTreeSet::from([start.clone()]);
    let mut stack = vec![start.clone()];
    while let Some(cur) = stack.pop() {
        for link in existing {
            if link.kind() != LinkKind::DependsOn || *link.source() != cur {
                continue;
            }
            if link.target() == goal {
                return true;
            }
            if visited.insert(link.target().clone()) {
                stack.push(link.target().clone());
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::ScopeNode;

    fn tree() -> ScopeTree<&'static str, u32> {
        ScopeTree::with_homes(
            [
                ScopeNode::channel(1, "me"),
                ScopeNode::channel(2, "me"),
                ScopeNode::channel(3, "me"),
                ScopeNode::channel(4, "me"),
                ScopeNode::channel(9, "team"),
            ],
            [("me", 1)],
        )
    }

    #[test]
    fn kinds_parse_print_and_order() {
        for kind in [LinkKind::DependsOn, LinkKind::Informs, LinkKind::RelatesTo] {
            assert_eq!(LinkKind::parse(kind.as_str()), Some(kind));
            assert_eq!(LinkKind::parse(&format!("  {kind} ")), Some(kind));
        }
        assert_eq!(LinkKind::parse("blocks"), None);
        assert!(LinkKind::RelatesTo.is_symmetric());
        assert!(!LinkKind::Informs.is_symmetric());
        assert!(LinkKind::DependsOn.priority() < LinkKind::Informs.priority());
        assert!(LinkKind::Informs.priority() < LinkKind::RelatesTo.priority());
        assert_eq!(
            serde_json::to_string(&LinkKind::DependsOn).unwrap(),
            "\"depends_on\""
        );
    }

    #[test]
    fn refuses_self_missing_and_long_notes() {
        let tree = tree();
        let none: [(u32, u32, LinkKind); 0] = [];
        assert_eq!(
            tree.validate_link(&2, &2, LinkKind::RelatesTo, None, &none),
            Err(LinkRefusal::SelfLink(2))
        );
        assert_eq!(
            tree.validate_link(&99, &2, LinkKind::Informs, None, &none),
            Err(LinkRefusal::MissingScope(99))
        );
        assert_eq!(
            tree.validate_link(&2, &99, LinkKind::Informs, None, &none),
            Err(LinkRefusal::MissingScope(99))
        );
        let long = "n".repeat(LINK_NOTE_MAX_CHARS + 1);
        assert_eq!(
            tree.validate_link(&2, &3, LinkKind::Informs, Some(&long), &none),
            Err(LinkRefusal::NoteTooLong {
                len: LINK_NOTE_MAX_CHARS + 1,
                max: LINK_NOTE_MAX_CHARS,
            })
        );
        let exact = "ü".repeat(LINK_NOTE_MAX_CHARS);
        assert!(
            tree.validate_link(&2, &3, LinkKind::Informs, Some(&exact), &none)
                .is_ok()
        );
    }

    #[test]
    fn relates_to_is_sorted_and_blank_notes_drop() {
        let tree = tree();
        let none: [ScopeLink<u32>; 0] = [];
        let link = tree
            .validate_link(&4, &2, LinkKind::RelatesTo, Some("   "), &none)
            .unwrap();
        assert_eq!((link.from, link.to, link.note), (2, 4, None));
        let link = tree
            .validate_link(&4, &2, LinkKind::Informs, Some(" why "), &none)
            .unwrap();
        assert_eq!((link.from, link.to), (4, 2));
        assert_eq!(link.note.as_deref(), Some("why"));
        // Links may cross Spaces.
        assert!(
            tree.validate_link(&9, &2, LinkKind::Informs, None, &none)
                .is_ok()
        );
    }

    #[test]
    fn depends_on_stays_acyclic_but_informs_may_loop() {
        let tree = tree();
        let existing = vec![
            (2, 3, LinkKind::DependsOn),
            (3, 4, LinkKind::DependsOn),
            (4, 2, LinkKind::Informs),
        ];
        assert_eq!(
            tree.validate_link(&4, &2, LinkKind::DependsOn, None, &existing),
            Err(LinkRefusal::DependencyCycle { from: 4, to: 2 })
        );
        assert_eq!(
            tree.validate_link(&3, &2, LinkKind::DependsOn, None, &existing),
            Err(LinkRefusal::DependencyCycle { from: 3, to: 2 })
        );
        assert!(
            tree.validate_link(&4, &2, LinkKind::Informs, None, &existing)
                .is_ok()
        );
        assert!(
            tree.validate_link(&2, &4, LinkKind::DependsOn, None, &existing)
                .is_ok()
        );
        assert!(depends_on_reaches(&existing, &2, &4));
        assert!(!depends_on_reaches(&existing, &4, &2));
        assert!(depends_on_reaches(&existing, &7, &7));
        assert_eq!(
            LinkRefusal::DependencyCycle { from: 4, to: 2 }.to_string(),
            "link 4 depends_on 2 would create a dependency cycle"
        );
    }

    #[test]
    fn reachability_survives_cyclic_existing_data() {
        // Stored data with a cycle (written before validation existed) must not loop forever.
        let existing = vec![
            (1u32, 2u32, LinkKind::DependsOn),
            (2, 1, LinkKind::DependsOn),
        ];
        assert!(!depends_on_reaches(&existing, &1, &5));
        assert!(depends_on_reaches(&existing, &1, &2));
    }
}
