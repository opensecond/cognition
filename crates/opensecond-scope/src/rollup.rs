//! Step 6 of the reading tour: where a roll-up goes.
//!
//! When a bounded Scope finishes, blocks, asks a question or moves a plan step, it sends a short
//! **roll-up** up the tree, so the Scopes above learn the outcome without reading its transcript.
//! The plan:
//!
//! - its **parent** gets a visible roll-up message (for a Channel, its Space's home Channel);
//! - every Scope it `informs` gets the roll-up too, as a visible event;
//! - every Scope that `depends_on` it, and every Scope it `informs`, is woken with a link event;
//! - `relates_to` never wakes anyone.
//!
//! The parent is never notified twice, and the source never notifies itself.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::link::{LinkEdge, LinkKind};
use crate::tree::ScopeTree;

/// Who receives a roll-up from one source Scope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollupTargets<Sc> {
    /// The direct parent: a visible roll-up message and a roll-up wake.
    pub parent: Option<Sc>,
    /// Scopes the source `informs` (not the source or parent): a visible roll-up event as well
    /// as a link wake. Sorted, no repeats.
    pub informs_recipients: Vec<Sc>,
    /// Scopes woken with a link event: those that `depends_on` the source and those it
    /// `informs` (not the source or parent). Sorted, no repeats.
    pub link_recipients: Vec<Sc>,
}

impl<Sc> Default for RollupTargets<Sc> {
    fn default() -> Self {
        Self {
            parent: None,
            informs_recipients: Vec::new(),
            link_recipients: Vec::new(),
        }
    }
}

impl<Sp: Ord + Clone, Sc: Ord + Clone, M> ScopeTree<Sp, Sc, M> {
    /// Plans the roll-up from `source`.
    #[must_use]
    pub fn rollup_targets<L: LinkEdge<Sc>>(&self, source: &Sc, links: &[L]) -> RollupTargets<Sc> {
        let parent = self.parent_of(source);
        let mut informs = BTreeSet::new();
        let mut recipients = BTreeSet::new();
        for link in links {
            let (candidate, is_informs) = match link.kind() {
                LinkKind::DependsOn if link.target() == source => (Some(link.source()), false),
                LinkKind::Informs if link.source() == source => (Some(link.target()), true),
                LinkKind::DependsOn | LinkKind::Informs | LinkKind::RelatesTo => (None, false),
            };
            if let Some(target) = candidate
                && target != source
                && Some(target) != parent.as_ref()
            {
                if is_informs {
                    informs.insert(target.clone());
                }
                recipients.insert(target.clone());
            }
        }
        RollupTargets {
            parent,
            informs_recipients: informs.into_iter().collect(),
            link_recipients: recipients.into_iter().collect(),
        }
    }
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
                ScopeNode::task(10, "me", 2),
                ScopeNode::task(11, "me", 10),
                ScopeNode::task(20, "me", 3),
                ScopeNode::channel(30, "team"),
                ScopeNode::thread(31, "team", 30),
            ],
            [("me", 1)],
        )
    }

    #[test]
    fn parent_informs_and_dependents_are_planned_once() {
        let tree = tree();
        let links = vec![
            (20, 10, LinkKind::DependsOn),
            (10, 3, LinkKind::Informs),
            (10, 2, LinkKind::Informs),
            (1, 20, LinkKind::RelatesTo),
            (10, 3, LinkKind::Informs),
            (10, 10, LinkKind::Informs),
        ];
        assert_eq!(
            tree.rollup_targets(&10, &links),
            RollupTargets {
                parent: Some(2),
                informs_recipients: vec![3],
                link_recipients: vec![3, 20],
            }
        );
        assert_eq!(
            tree.rollup_targets(&20, &links),
            RollupTargets {
                parent: Some(3),
                ..RollupTargets::default()
            }
        );
    }

    #[test]
    fn channels_roll_up_to_the_home_or_nowhere() {
        let tree = tree();
        let none: [(u32, u32, LinkKind); 0] = [];
        assert_eq!(tree.rollup_targets(&2, &none).parent, Some(1));
        assert_eq!(tree.rollup_targets(&1, &none).parent, None);
        // A Space with no home: a Channel has nowhere above it.
        assert_eq!(tree.rollup_targets(&30, &none).parent, None);
        assert_eq!(tree.rollup_targets(&31, &none).parent, Some(30));
        assert_eq!(tree.rollup_targets(&999, &none), RollupTargets::default());
    }
}
