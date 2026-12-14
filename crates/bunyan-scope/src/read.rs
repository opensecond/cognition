//! Step 5 of the reading tour: which Scopes a Scope may read.
//!
//! The structural rule: a Scope may read itself, every ancestor, every descendant and every
//! Scope it shares a link with (either direction). This answers "is it connected?", never "may
//! this person or agent see it?": a host combines it with its own access check (for example,
//! that everyone who can view the reading Scope can also view the source) before it packs any
//! context.

use std::collections::BTreeSet;

use crate::link::LinkEdge;
use crate::tree::ScopeTree;

/// Why reading another Scope was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ReadRefusal<Sc> {
    /// The reader or the target is not in the tree.
    #[error("scope {0} does not exist")]
    UnknownScope(Sc),
    /// The target is neither on the reader's tree line nor linked to it.
    #[error(
        "scope {reader} may not read scope {target} (not an ancestor, descendant, or linked scope)"
    )]
    NotAllowed {
        /// The reading Scope.
        reader: Sc,
        /// The Scope it asked for.
        target: Sc,
    },
}

impl<Sp: Ord + Clone, Sc: Ord + Clone, M> ScopeTree<Sp, Sc, M> {
    /// Whether `reader` may read `target`: itself, an ancestor, a descendant, or a direct link
    /// peer in either direction.
    #[must_use]
    pub fn may_read<L: LinkEdge<Sc>>(&self, reader: &Sc, target: &Sc, links: &[L]) -> bool {
        if reader == target || self.is_ancestor(target, reader) || self.is_ancestor(reader, target)
        {
            return true;
        }
        links.iter().any(|link| {
            (link.source() == reader && link.target() == target)
                || (link.source() == target && link.target() == reader)
        })
    }

    /// Like [`Self::may_read`], with a reason when the answer is no.
    ///
    /// # Errors
    ///
    /// Returns [`ReadRefusal`] when either Scope is unknown or the read is not allowed.
    pub fn check_read<L: LinkEdge<Sc>>(
        &self,
        reader: &Sc,
        target: &Sc,
        links: &[L],
    ) -> Result<(), ReadRefusal<Sc>> {
        for scope in [reader, target] {
            if !self.contains(scope) {
                return Err(ReadRefusal::UnknownScope(scope.clone()));
            }
        }
        if !self.may_read(reader, target, links) {
            return Err(ReadRefusal::NotAllowed {
                reader: reader.clone(),
                target: target.clone(),
            });
        }
        Ok(())
    }

    /// Every loaded Scope `reader` may read. Empty when `reader` is unknown.
    #[must_use]
    pub fn readable_nodes<L: LinkEdge<Sc>>(&self, reader: &Sc, links: &[L]) -> BTreeSet<Sc> {
        let mut allowed = BTreeSet::new();
        if !self.contains(reader) {
            return allowed;
        }
        allowed.insert(reader.clone());
        allowed.extend(
            self.ancestors(reader)
                .into_iter()
                .filter(|ancestor| self.contains(ancestor)),
        );
        allowed.extend(self.descendants(reader));
        for link in links {
            if link.source() == reader && self.contains(link.target()) {
                allowed.insert(link.target().clone());
            } else if link.target() == reader && self.contains(link.source()) {
                allowed.insert(link.source().clone());
            }
        }
        allowed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::link::LinkKind;
    use crate::node::ScopeNode;

    #[test]
    fn tree_line_and_links_decide_reads() {
        let tree: ScopeTree<&str, u32> = ScopeTree::with_homes(
            [
                ScopeNode::channel(1, "me"),
                ScopeNode::channel(2, "me"),
                ScopeNode::channel(3, "me"),
                ScopeNode::task(10, "me", 2),
                ScopeNode::task(11, "me", 10),
                ScopeNode::task(20, "me", 3),
                ScopeNode::thread(40, "me", 404),
            ],
            [("me", 1)],
        );
        let links = vec![(20, 10, LinkKind::DependsOn), (10, 3, LinkKind::Informs)];

        assert!(tree.may_read(&10, &10, &links));
        assert!(tree.may_read(&10, &1, &links));
        assert!(tree.may_read(&1, &11, &links));
        assert!(tree.may_read(&10, &20, &links));
        assert!(tree.may_read(&20, &10, &links));
        assert!(!tree.may_read(&11, &20, &links));
        assert_eq!(
            tree.check_read(&11, &20, &links),
            Err(ReadRefusal::NotAllowed {
                reader: 11,
                target: 20
            })
        );
        assert_eq!(
            tree.check_read(&99, &20, &links),
            Err(ReadRefusal::UnknownScope(99))
        );
        assert_eq!(
            tree.check_read(&10, &99, &links),
            Err(ReadRefusal::UnknownScope(99))
        );
        assert_eq!(tree.check_read(&10, &3, &links), Ok(()));
        assert_eq!(
            tree.readable_nodes(&10, &links),
            BTreeSet::from([1, 2, 3, 10, 11, 20])
        );
        assert!(tree.readable_nodes(&99, &links).is_empty());
        // A dangling ancestor is not reported as readable.
        assert_eq!(tree.readable_nodes(&40, &links), BTreeSet::from([40]));
        assert_eq!(
            ReadRefusal::NotAllowed {
                reader: 11,
                target: 20
            }
            .to_string(),
            "scope 11 may not read scope 20 (not an ancestor, descendant, or linked scope)"
        );
    }
}
