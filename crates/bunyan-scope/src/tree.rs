//! Step 2 of the reading tour: the tree, its walks and the rules for changing it.
//!
//! [`ScopeTree`] is an in-memory view of every Scope a host has loaded. It is **rooted at
//! Spaces**: each ongoing Scope sits directly under its Space, and each bounded Scope under a
//! parent Scope of the same Space.
//!
//! A Space may name one Channel as its **home** (in a personal assistant, the main
//! conversation). The home Channel is the implicit parent of every other Channel of its Space
//! for upward walks: their roll-ups land there, and their ancestor walk ends there. A Space
//! with no home has flat roots, and a Channel's walk ends at the Channel.
//!
//! Building a tree never fails. Stored data can be old or inconsistent (a dangling parent, a
//! cycle written by a bug), so every walk stops safely on such data. The `validate_*` methods
//! are the gate for *new* changes and refuse anything that breaks the rules.

use std::collections::{BTreeMap, BTreeSet};

use crate::node::{Lifetime, Parent, ScopeNode};

/// Maximum number of ancestors a Scope may have, counting the home Channel.
pub const MAX_TREE_DEPTH: usize = 16;

/// Why a proposed tree change or new Scope was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ScopeRefusal<Sp, Sc> {
    /// A Scope cannot be its own parent.
    #[error("scope {0} cannot be its own parent")]
    SelfParent(Sc),
    /// The change would make a Scope its own ancestor.
    #[error(
        "scope {scope} cannot have {ancestor} as parent because {scope} is already its ancestor"
    )]
    Cycle {
        /// The Scope being moved.
        scope: Sc,
        /// The proposed parent, which already descends from `scope`.
        ancestor: Sc,
    },
    /// The named parent Scope is not in the tree.
    #[error("parent scope {0} does not exist")]
    MissingParent(Sc),
    /// A Space's home Channel sits directly under its Space.
    #[error("home channel {0} cannot have a parent scope")]
    HomeCannotHaveParent(Sc),
    /// A Space's home Channel is ongoing.
    #[error("home channel {0} cannot be a bounded scope")]
    HomeCannotBeBounded(Sc),
    /// An ongoing Scope sits directly under its Space: Channels never nest.
    #[error("an ongoing scope sits directly under its space")]
    OngoingMustSitUnderSpace,
    /// A bounded Scope needs a parent Scope.
    #[error("a bounded scope needs a parent scope")]
    BoundedNeedsParentScope,
    /// A parent Scope must be in the same Space.
    #[error("parent scope {parent} is in space {actual}, expected space {expected}")]
    CrossSpaceParent {
        /// The proposed parent.
        parent: Sc,
        /// The Space the child is in.
        expected: Sp,
        /// The Space the parent is in.
        actual: Sp,
    },
    /// A bounded Scope's new parent must stay under the Channel it already belongs to.
    #[error("parent scope {parent} is outside channel {expected}")]
    CrossChannelParent {
        /// The proposed parent.
        parent: Sc,
        /// The Channel the Scope must stay under.
        expected: Sc,
        /// The Channel the proposed parent is under (`None` when its chain is dangling).
        actual: Option<Sc>,
    },
    /// Nesting would go deeper than [`MAX_TREE_DEPTH`].
    #[error("scope tree depth exceeds the limit of {0}")]
    TooDeep(usize),
}

/// In-memory view of the Scope tree: walks, home Channels, and validation of new changes.
#[derive(Clone, Debug)]
pub struct ScopeTree<Sp, Sc, M = u64> {
    nodes: BTreeMap<Sc, ScopeNode<Sp, Sc, M>>,
    children: BTreeMap<Sc, Vec<Sc>>,
    homes: BTreeMap<Sp, Sc>,
}

impl<Sp, Sc, M> Default for ScopeTree<Sp, Sc, M> {
    fn default() -> Self {
        Self {
            nodes: BTreeMap::new(),
            children: BTreeMap::new(),
            homes: BTreeMap::new(),
        }
    }
}

impl<Sp: Ord + Clone, Sc: Ord + Clone, M> ScopeTree<Sp, Sc, M> {
    /// Builds a tree with no home Channels: every Channel is a root of its Space.
    #[must_use]
    pub fn new(nodes: impl IntoIterator<Item = ScopeNode<Sp, Sc, M>>) -> Self {
        Self::with_homes(nodes, std::iter::empty())
    }

    /// Builds a tree and names each Space's home Channel.
    ///
    /// A home is kept only when its Scope is in `nodes`, is ongoing, sits directly under its
    /// Space, and belongs to that Space. The first valid home named for a Space wins. When the
    /// same Scope id appears twice in `nodes`, the last one wins.
    #[must_use]
    pub fn with_homes(
        nodes: impl IntoIterator<Item = ScopeNode<Sp, Sc, M>>,
        homes: impl IntoIterator<Item = (Sp, Sc)>,
    ) -> Self {
        let mut tree = Self::default();
        for node in nodes {
            tree.nodes.insert(node.id.clone(), node);
        }
        for (space, home) in homes {
            let valid = tree.nodes.get(&home).is_some_and(|node| {
                node.space == space && node.is_ongoing() && node.parent == Parent::Space
            });
            if valid {
                tree.homes.entry(space).or_insert(home);
            }
        }
        let ids: Vec<Sc> = tree.nodes.keys().cloned().collect();
        for id in ids {
            if let Some(parent) = tree.parent_of(&id) {
                // Node ids are visited in order, so every child list comes out sorted.
                tree.children.entry(parent).or_default().push(id);
            }
        }
        tree
    }

    /// Number of Scopes in the tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the tree has no Scopes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Looks up a Scope.
    #[must_use]
    pub fn get(&self, id: &Sc) -> Option<&ScopeNode<Sp, Sc, M>> {
        self.nodes.get(id)
    }

    /// Whether the Scope is in the tree.
    #[must_use]
    pub fn contains(&self, id: &Sc) -> bool {
        self.nodes.contains_key(id)
    }

    /// Every Scope, by id.
    pub fn nodes(&self) -> impl Iterator<Item = &ScopeNode<Sp, Sc, M>> {
        self.nodes.values()
    }

    /// The Space a Scope belongs to.
    #[must_use]
    pub fn space_of(&self, id: &Sc) -> Option<&Sp> {
        self.nodes.get(id).map(|node| &node.space)
    }

    /// The home Channel of `space`, if it has one.
    #[must_use]
    pub fn home_of(&self, space: &Sp) -> Option<&Sc> {
        self.homes.get(space)
    }

    /// Whether `id` is its Space's home Channel.
    #[must_use]
    pub fn is_home(&self, id: &Sc) -> bool {
        self.nodes
            .get(id)
            .is_some_and(|node| self.homes.get(&node.space) == Some(id))
    }

    /// The Scope an upward walk goes to next.
    ///
    /// For a bounded Scope (or old data that nests a Channel), its stored parent, even when that
    /// parent is not loaded. For a Channel, its Space's home, unless the Channel is the home or
    /// the Space has none. `None` for an unknown or self-parented Scope.
    #[must_use]
    pub fn parent_of(&self, id: &Sc) -> Option<Sc> {
        let node = self.nodes.get(id)?;
        match &node.parent {
            Parent::Scope(parent) => (parent != id).then(|| parent.clone()),
            Parent::Space => self
                .homes
                .get(&node.space)
                .filter(|home| *home != id)
                .cloned(),
        }
    }

    /// Ancestors of `id`, closest first, stopping safely if the data holds a cycle.
    #[must_use]
    pub fn ancestors(&self, id: &Sc) -> Vec<Sc> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::from([id.clone()]);
        let mut cur = id.clone();
        while let Some(parent) = self.parent_of(&cur) {
            if !seen.insert(parent.clone()) {
                break;
            }
            out.push(parent.clone());
            cur = parent;
        }
        out
    }

    /// How many ancestors `id` has (the home Channel counts).
    #[must_use]
    pub fn depth(&self, id: &Sc) -> usize {
        self.ancestors(id).len()
    }

    /// Whether `candidate` is strictly above `of`.
    #[must_use]
    pub fn is_ancestor(&self, candidate: &Sc, of: &Sc) -> bool {
        candidate != of && self.ancestors(of).contains(candidate)
    }

    /// The Channel a Scope belongs to: the Scope itself when it is ongoing, else its nearest
    /// ongoing ancestor. `None` for an unknown Scope or a dangling chain.
    #[must_use]
    pub fn top_channel(&self, id: &Sc) -> Option<Sc> {
        if self.nodes.get(id).is_some_and(ScopeNode::is_ongoing) {
            return Some(id.clone());
        }
        self.ancestors(id)
            .into_iter()
            .find(|ancestor| self.nodes.get(ancestor).is_some_and(ScopeNode::is_ongoing))
    }

    /// Direct children of `id`, sorted by id. A home Channel's children include the other
    /// Channels of its Space.
    #[must_use]
    pub fn children(&self, id: &Sc) -> &[Sc] {
        self.children.get(id).map_or(&[], Vec::as_slice)
    }

    /// Every Scope below `id`, breadth first.
    #[must_use]
    pub fn descendants(&self, id: &Sc) -> Vec<Sc> {
        let mut seen = BTreeSet::from([id.clone()]);
        let mut out: Vec<Sc> = self
            .children(id)
            .iter()
            .filter(|kid| seen.insert((*kid).clone()))
            .cloned()
            .collect();
        let mut idx = 0;
        while idx < out.len() {
            let cur = out[idx].clone();
            idx += 1;
            for kid in self.children(&cur) {
                if seen.insert(kid.clone()) {
                    out.push(kid.clone());
                }
            }
        }
        out
    }

    /// How many levels the subtree under `id` goes down (0 for a leaf).
    #[must_use]
    pub fn subtree_height(&self, id: &Sc) -> usize {
        let mut seen = BTreeSet::from([id.clone()]);
        let mut stack = vec![(id.clone(), 0usize)];
        let mut max_depth = 0usize;
        while let Some((cur, depth)) = stack.pop() {
            max_depth = max_depth.max(depth);
            for kid in self.children(&cur) {
                if seen.insert(kid.clone()) {
                    stack.push((kid.clone(), depth + 1));
                }
            }
        }
        max_depth
    }

    /// The Channels (ongoing Scopes) of `space`, sorted by id.
    #[must_use]
    pub fn channels(&self, space: &Sp) -> Vec<Sc> {
        self.nodes
            .values()
            .filter(|node| node.space == *space && node.is_ongoing())
            .map(|node| node.id.clone())
            .collect()
    }

    /// Whether `id` is a Task whose parent is a Task.
    #[must_use]
    pub fn is_subtask(&self, id: &Sc) -> bool {
        let Some(node) = self.nodes.get(id) else {
            return false;
        };
        node.is_task()
            && node
                .parent
                .scope()
                .and_then(|parent| self.nodes.get(parent))
                .is_some_and(ScopeNode::is_task)
    }

    /// `scope` followed by its ancestors: the order in which settings are inherited.
    ///
    /// With `include_home` false, home Channels are left out, so a home's own settings do not
    /// pass for a child's. A home asking for its own chain then gets an empty list.
    #[must_use]
    pub fn inheritance_chain(&self, scope: &Sc, include_home: bool) -> Vec<Sc> {
        let mut chain = Vec::new();
        if include_home || !self.is_home(scope) {
            chain.push(scope.clone());
        }
        for ancestor in self.ancestors(scope) {
            if include_home || !self.is_home(&ancestor) {
                chain.push(ancestor);
            }
        }
        chain
    }

    /// Validates moving `scope` under `parent` with `lifetime`.
    ///
    /// For a bounded Scope, `expected_top` names the Channel it must stay under. Checks, in
    /// order: home rules, self parent, missing parent, cycle, Space, flat Channels, Channel,
    /// depth.
    ///
    /// # Errors
    ///
    /// Returns the first [`ScopeRefusal`] the move breaks.
    pub fn validate_parent(
        &self,
        scope: &Sc,
        parent: &Parent<Sc>,
        lifetime: Lifetime,
        expected_top: Option<&Sc>,
    ) -> Result<(), ScopeRefusal<Sp, Sc>> {
        if self.is_home(scope) {
            if lifetime.is_bounded() {
                return Err(ScopeRefusal::HomeCannotBeBounded(scope.clone()));
            }
            if parent.scope().is_some() {
                return Err(ScopeRefusal::HomeCannotHaveParent(scope.clone()));
            }
            return Ok(());
        }
        let parent = match parent {
            Parent::Space => {
                if lifetime.is_bounded() {
                    return Err(ScopeRefusal::BoundedNeedsParentScope);
                }
                let under_home = self
                    .space_of(scope)
                    .is_some_and(|space| self.homes.contains_key(space));
                let depth = usize::from(under_home) + self.subtree_height(scope);
                return Self::check_depth(depth);
            }
            Parent::Scope(parent) => parent,
        };
        if parent == scope {
            return Err(ScopeRefusal::SelfParent(scope.clone()));
        }
        if !self.contains(parent) {
            return Err(ScopeRefusal::MissingParent(parent.clone()));
        }
        if self.is_ancestor(scope, parent) {
            return Err(ScopeRefusal::Cycle {
                scope: scope.clone(),
                ancestor: parent.clone(),
            });
        }
        if let (Some(expected), Some(actual)) = (self.space_of(scope), self.space_of(parent))
            && expected != actual
        {
            return Err(ScopeRefusal::CrossSpaceParent {
                parent: parent.clone(),
                expected: expected.clone(),
                actual: actual.clone(),
            });
        }
        if lifetime.is_ongoing() {
            return Err(ScopeRefusal::OngoingMustSitUnderSpace);
        }
        if let Some(expected) = expected_top {
            let actual = self.top_channel(parent);
            if actual.as_ref() != Some(expected) {
                return Err(ScopeRefusal::CrossChannelParent {
                    parent: parent.clone(),
                    expected: expected.clone(),
                    actual,
                });
            }
        }
        Self::check_depth(self.depth(parent) + 1 + self.subtree_height(scope))
    }

    /// Validates creating a new Scope with `lifetime` in `space` under `parent`.
    ///
    /// # Errors
    ///
    /// Returns the first [`ScopeRefusal`] the new Scope would break.
    pub fn validate_new_scope(
        &self,
        space: &Sp,
        parent: &Parent<Sc>,
        lifetime: Lifetime,
    ) -> Result<(), ScopeRefusal<Sp, Sc>> {
        let parent = match parent {
            Parent::Space if lifetime.is_bounded() => {
                return Err(ScopeRefusal::BoundedNeedsParentScope);
            }
            Parent::Space => return Ok(()),
            Parent::Scope(parent) => parent,
        };
        let Some(actual) = self.space_of(parent) else {
            return Err(ScopeRefusal::MissingParent(parent.clone()));
        };
        if actual != space {
            return Err(ScopeRefusal::CrossSpaceParent {
                parent: parent.clone(),
                expected: space.clone(),
                actual: actual.clone(),
            });
        }
        if lifetime.is_ongoing() {
            return Err(ScopeRefusal::OngoingMustSitUnderSpace);
        }
        Self::check_depth(self.depth(parent) + 1)
    }

    const fn check_depth(depth: usize) -> Result<(), ScopeRefusal<Sp, Sc>> {
        if depth > MAX_TREE_DEPTH {
            return Err(ScopeRefusal::TooDeep(MAX_TREE_DEPTH));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::BoundedKind;

    type Node = ScopeNode<&'static str, u32>;
    type Tree = ScopeTree<&'static str, u32>;

    const ME: &str = "personal";
    const TEAM: &str = "team";

    /// Personal Space with home 1, Channels 2 and 3, Tasks 10 > 11 under 2, Thread 12 under the
    /// home, Task 20 under 3; a team Space with no home and Channels 30 and 31, Thread 32.
    fn sample() -> Tree {
        Tree::with_homes(
            [
                Node::channel(1, ME),
                Node::channel(2, ME),
                Node::channel(3, ME),
                Node::task(10, ME, 2).with_anchor(5),
                Node::task(11, ME, 10).with_anchor(9),
                Node::thread(12, ME, 1),
                Node::task(20, ME, 3),
                Node::channel(30, TEAM),
                Node::channel(31, TEAM),
                Node::thread(32, TEAM, 30),
            ],
            [(ME, 1)],
        )
    }

    #[test]
    fn walks_follow_the_space_rooted_tree() {
        let tree = sample();
        assert_eq!(tree.len(), 10);
        assert!(!tree.is_empty());
        assert_eq!(tree.home_of(&ME), Some(&1));
        assert_eq!(tree.home_of(&TEAM), None);
        assert!(tree.is_home(&1));
        assert!(!tree.is_home(&2));

        assert_eq!(tree.ancestors(&1), Vec::<u32>::new());
        assert_eq!(tree.ancestors(&2), vec![1]);
        assert_eq!(tree.ancestors(&11), vec![10, 2, 1]);
        assert_eq!(tree.depth(&11), 3);
        // A Space without a home: Channels are roots.
        assert_eq!(tree.ancestors(&30), Vec::<u32>::new());
        assert_eq!(tree.ancestors(&32), vec![30]);

        assert!(tree.is_ancestor(&2, &11));
        assert!(!tree.is_ancestor(&11, &11));
        assert!(!tree.is_ancestor(&3, &11));

        assert_eq!(tree.top_channel(&1), Some(1));
        assert_eq!(tree.top_channel(&2), Some(2));
        assert_eq!(tree.top_channel(&11), Some(2));
        assert_eq!(tree.top_channel(&12), Some(1));
        assert_eq!(tree.top_channel(&32), Some(30));
        assert_eq!(tree.top_channel(&999), None);

        assert_eq!(tree.children(&1), &[2, 3, 12]);
        assert_eq!(tree.children(&30), &[32]);
        assert_eq!(tree.descendants(&2), vec![10, 11]);
        assert_eq!(tree.descendants(&1), vec![2, 3, 12, 10, 20, 11]);
        assert_eq!(tree.subtree_height(&2), 2);
        assert_eq!(tree.subtree_height(&11), 0);

        assert_eq!(tree.channels(&ME), vec![1, 2, 3]);
        assert_eq!(tree.channels(&TEAM), vec![30, 31]);
        assert_eq!(tree.space_of(&32), Some(&TEAM));
        assert!(tree.is_subtask(&11));
        assert!(!tree.is_subtask(&10));
        assert!(!tree.is_subtask(&12));
        assert!(!tree.is_subtask(&999));
    }

    #[test]
    fn inheritance_chain_leaves_out_homes_on_request() {
        let tree = sample();
        assert_eq!(tree.inheritance_chain(&11, false), vec![11, 10, 2]);
        assert_eq!(tree.inheritance_chain(&11, true), vec![11, 10, 2, 1]);
        assert_eq!(tree.inheritance_chain(&1, false), Vec::<u32>::new());
        assert_eq!(tree.inheritance_chain(&1, true), vec![1]);
        assert_eq!(tree.inheritance_chain(&32, false), vec![32, 30]);
    }

    #[test]
    fn invalid_homes_are_ignored() {
        let tree = Tree::with_homes(
            [
                Node::channel(1, ME),
                Node::task(2, ME, 1),
                Node::channel(3, TEAM),
                Node::channel(4, ME),
            ],
            [(ME, 2), (TEAM, 1), (ME, 99), (ME, 4), (ME, 1)],
        );
        // 2 is bounded, 1 is in another Space, 99 is unknown; 4 is the first valid home.
        assert_eq!(tree.home_of(&ME), Some(&4));
        assert_eq!(tree.home_of(&TEAM), None);
        assert_eq!(tree.parent_of(&1), Some(4));
        assert_eq!(tree.parent_of(&4), None);
    }

    #[test]
    fn walks_survive_cycles_dangling_parents_and_self_parents() {
        let tree = Tree::new([
            Node::task(1, ME, 2),
            Node::task(2, ME, 1),
            Node::thread(3, ME, 404),
            Node::thread(4, ME, 4),
        ]);
        assert_eq!(tree.ancestors(&1), vec![2]);
        assert_eq!(tree.top_channel(&1), None);
        assert_eq!(tree.descendants(&1), vec![2]);
        assert_eq!(tree.subtree_height(&1), 1);
        // A dangling parent is still reported as the parent.
        assert_eq!(tree.parent_of(&3), Some(404));
        assert_eq!(tree.ancestors(&3), vec![404]);
        assert_eq!(tree.children(&404), &[3]);
        // A self parent is no parent.
        assert_eq!(tree.parent_of(&4), None);
        assert_eq!(tree.children(&4), &[] as &[u32]);
        assert_eq!(tree.parent_of(&999), None);
    }

    #[test]
    fn duplicate_ids_keep_the_last_node() {
        let tree = Tree::new([Node::channel(1, ME), Node::thread(2, ME, 1), {
            let mut node = Node::thread(2, ME, 1);
            node.lifetime = Lifetime::Bounded(BoundedKind::Task);
            node
        }]);
        assert_eq!(tree.len(), 2);
        assert!(tree.get(&2).unwrap().is_task());
        assert_eq!(tree.children(&1), &[2]);
    }

    #[test]
    fn validate_parent_applies_home_space_and_channel_rules() {
        let tree = sample();
        let task = Lifetime::Bounded(BoundedKind::Task);

        assert_eq!(
            tree.validate_parent(&1, &Parent::Scope(2), Lifetime::Ongoing, None),
            Err(ScopeRefusal::HomeCannotHaveParent(1))
        );
        assert_eq!(
            tree.validate_parent(&1, &Parent::Space, task, None),
            Err(ScopeRefusal::HomeCannotBeBounded(1))
        );
        assert_eq!(
            tree.validate_parent(&1, &Parent::Space, Lifetime::Ongoing, None),
            Ok(())
        );
        assert_eq!(
            tree.validate_parent(&10, &Parent::Scope(10), task, None),
            Err(ScopeRefusal::SelfParent(10))
        );
        assert_eq!(
            tree.validate_parent(&10, &Parent::Scope(11), task, None),
            Err(ScopeRefusal::Cycle {
                scope: 10,
                ancestor: 11
            })
        );
        assert_eq!(
            tree.validate_parent(&10, &Parent::Scope(999), task, None),
            Err(ScopeRefusal::MissingParent(999))
        );
        assert_eq!(
            tree.validate_parent(&10, &Parent::Scope(30), task, None),
            Err(ScopeRefusal::CrossSpaceParent {
                parent: 30,
                expected: ME,
                actual: TEAM
            })
        );
        assert_eq!(
            tree.validate_parent(&3, &Parent::Scope(2), Lifetime::Ongoing, None),
            Err(ScopeRefusal::OngoingMustSitUnderSpace)
        );
        assert_eq!(
            tree.validate_parent(&10, &Parent::Space, task, None),
            Err(ScopeRefusal::BoundedNeedsParentScope)
        );
        assert_eq!(
            tree.validate_parent(&10, &Parent::Scope(20), task, Some(&2)),
            Err(ScopeRefusal::CrossChannelParent {
                parent: 20,
                expected: 2,
                actual: Some(3)
            })
        );
        assert_eq!(
            tree.validate_parent(&11, &Parent::Scope(10), task, Some(&2)),
            Ok(())
        );
        assert_eq!(
            tree.validate_parent(&2, &Parent::Space, Lifetime::Ongoing, None),
            Ok(())
        );
    }

    #[test]
    fn depth_limit_is_exact() {
        // Home 1, Channel 2, then a chain of Tasks 100.. under 2.
        let mut nodes = vec![Node::channel(1, ME), Node::channel(2, ME)];
        let mut parent = 2;
        for step in 0..u32::try_from(MAX_TREE_DEPTH - 2).unwrap() {
            let id = 100 + step;
            nodes.push(Node::task(id, ME, parent));
            parent = id;
        }
        let tree = Tree::with_homes(nodes, [(ME, 1)]);
        // The deepest Task has 15 ancestors: one more level is exactly the limit.
        assert_eq!(tree.depth(&parent), MAX_TREE_DEPTH - 1);
        let task = Lifetime::Bounded(BoundedKind::Task);
        assert_eq!(
            tree.validate_new_scope(&ME, &Parent::Scope(parent), task),
            Ok(())
        );
        let mut deeper = tree.nodes().cloned().collect::<Vec<_>>();
        deeper.push(Node::task(999, ME, parent));
        let tree = Tree::with_homes(deeper, [(ME, 1)]);
        assert_eq!(
            tree.validate_new_scope(&ME, &Parent::Scope(999), task),
            Err(ScopeRefusal::TooDeep(MAX_TREE_DEPTH))
        );
        // Moving the 15-level chain under 100 counts its whole height: under the home's Thread
        // it lands exactly at the limit, under Channel 3's Task one level past it.
        let mut wider = tree.nodes().cloned().collect::<Vec<_>>();
        wider.extend([
            Node::channel(3, ME),
            Node::thread(12, ME, 1),
            Node::task(20, ME, 3),
        ]);
        let tree = Tree::with_homes(wider, [(ME, 1)]);
        assert_eq!(tree.subtree_height(&100), MAX_TREE_DEPTH - 2);
        assert_eq!(
            tree.validate_parent(&100, &Parent::Scope(12), task, None),
            Ok(())
        );
        assert_eq!(
            tree.validate_parent(&100, &Parent::Scope(20), task, None),
            Err(ScopeRefusal::TooDeep(MAX_TREE_DEPTH))
        );
    }

    #[test]
    fn validate_new_scope_checks_shape_and_space() {
        let tree = sample();
        let thread = Lifetime::Bounded(BoundedKind::Thread);
        assert_eq!(
            tree.validate_new_scope(&ME, &Parent::Space, Lifetime::Ongoing),
            Ok(())
        );
        assert_eq!(
            tree.validate_new_scope(&ME, &Parent::Space, thread),
            Err(ScopeRefusal::BoundedNeedsParentScope)
        );
        assert_eq!(
            tree.validate_new_scope(&ME, &Parent::Scope(2), Lifetime::Ongoing),
            Err(ScopeRefusal::OngoingMustSitUnderSpace)
        );
        assert_eq!(
            tree.validate_new_scope(&ME, &Parent::Scope(404), thread),
            Err(ScopeRefusal::MissingParent(404))
        );
        assert_eq!(
            tree.validate_new_scope(&TEAM, &Parent::Scope(2), thread),
            Err(ScopeRefusal::CrossSpaceParent {
                parent: 2,
                expected: TEAM,
                actual: ME
            })
        );
        assert_eq!(
            tree.validate_new_scope(&TEAM, &Parent::Scope(32), thread),
            Ok(())
        );
    }

    #[test]
    fn refusals_read_well() {
        let refusal: ScopeRefusal<&str, u32> = ScopeRefusal::CrossSpaceParent {
            parent: 30,
            expected: ME,
            actual: TEAM,
        };
        assert_eq!(
            refusal.to_string(),
            "parent scope 30 is in space team, expected space personal"
        );
        let refusal: ScopeRefusal<&str, u32> = ScopeRefusal::TooDeep(MAX_TREE_DEPTH);
        assert_eq!(
            refusal.to_string(),
            "scope tree depth exceeds the limit of 16"
        );
    }

    #[test]
    fn string_ids_work() {
        let tree: ScopeTree<String, String> = ScopeTree::with_homes(
            [
                ScopeNode::channel("general".to_owned(), "acme".to_owned()),
                ScopeNode::channel("launch".to_owned(), "acme".to_owned()),
                ScopeNode::thread(
                    "launch/q1".to_owned(),
                    "acme".to_owned(),
                    "launch".to_owned(),
                ),
            ],
            [("acme".to_owned(), "general".to_owned())],
        );
        assert_eq!(
            tree.ancestors(&"launch/q1".to_owned()),
            vec!["launch".to_owned(), "general".to_owned()]
        );
    }
}
