//! Invariants checked on many randomly grown trees.
//!
//! Each tree is grown only through the crate's own gates (`validate_new_scope`,
//! `validate_link`), with a small seeded generator so every run is the same. The checks then
//! hold for every Scope and every pair of Scopes.

use std::collections::BTreeSet;

use opensecond_scope::{
    BoundedKind, Budget, CardEntry, ContextInput, ContextMessage, Lifetime, LinkKind,
    LinkedCardEntry, MAX_TREE_DEPTH, Parent, ScopeLink, ScopeNode, ScopeTree, assemble_context,
    depends_on_reaches,
};

/// xorshift64*: tiny, seeded and good enough to shuffle test cases.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap()).unwrap()
    }
}

type Tree = ScopeTree<u8, u32>;
type Node = ScopeNode<u8, u32>;

const SPACES: [u8; 3] = [0, 1, 2];

/// Grows a tree of up to `size` Scopes in three Spaces; Spaces 0 and 1 get a home Channel.
fn grow(rng: &mut Rng, size: u32) -> (Tree, Vec<ScopeLink<u32>>) {
    let mut nodes: Vec<Node> = SPACES
        .iter()
        .map(|&s| Node::channel(u32::from(s), s))
        .collect();
    let homes = [(0u8, 0u32), (1, 1)];
    let mut tree = Tree::with_homes(nodes.clone(), homes);
    for id in 3..size {
        let space = SPACES[rng.below(SPACES.len())];
        let (parent, lifetime) = if rng.below(4) == 0 {
            (Parent::Space, Lifetime::Ongoing)
        } else {
            let pick = &nodes[rng.below(nodes.len())];
            let kind = if rng.below(2) == 0 {
                BoundedKind::Thread
            } else {
                BoundedKind::Task
            };
            (Parent::Scope(pick.id), Lifetime::Bounded(kind))
        };
        if tree.validate_new_scope(&space, &parent, lifetime).is_err() {
            continue;
        }
        nodes.push(Node {
            id,
            space,
            parent,
            lifetime,
            anchor: None,
        });
        tree = Tree::with_homes(nodes.clone(), homes);
    }
    let mut links: Vec<ScopeLink<u32>> = Vec::new();
    let ids: Vec<u32> = tree.nodes().map(|n| n.id).collect();
    for _ in 0..ids.len() * 2 {
        let from = ids[rng.below(ids.len())];
        let to = ids[rng.below(ids.len())];
        let kind = [LinkKind::DependsOn, LinkKind::Informs, LinkKind::RelatesTo][rng.below(3)];
        if let Ok(link) = tree.validate_link(&from, &to, kind, None, &links) {
            links.push(link);
        }
    }
    (tree, links)
}

#[test]
fn grown_trees_keep_every_invariant() {
    let mut rng = Rng(0x5EED_CAFE_F00D_BEEF);
    let (mut subtasks, mut link_count, mut deep) = (0, 0, 0);
    for round in 0..60 {
        let (tree, links) = grow(&mut rng, 20 + round);
        let ids: Vec<u32> = tree.nodes().map(|n| n.id).collect();
        link_count += links.len();
        subtasks += ids.iter().filter(|id| tree.is_subtask(id)).count();
        deep += ids.iter().filter(|id| tree.depth(id) >= 4).count();
        for &x in &ids {
            let node = tree.get(&x).unwrap();
            let ancestors = tree.ancestors(&x);
            let unique: BTreeSet<u32> = ancestors.iter().copied().collect();
            assert_eq!(unique.len(), ancestors.len(), "no repeats above {x}");
            assert!(!unique.contains(&x), "{x} is not its own ancestor");
            assert!(ancestors.len() <= MAX_TREE_DEPTH, "{x} within depth");

            // Never across Spaces, and Channels only ever have their home above them.
            for a in &ancestors {
                assert_eq!(tree.space_of(a), Some(&node.space));
            }
            if node.is_ongoing() {
                let home: Vec<u32> = tree.home_of(&node.space).copied().into_iter().collect();
                let expected: Vec<u32> = home.into_iter().filter(|h| *h != x).collect();
                assert_eq!(ancestors, expected, "Channel {x} is flat");
            }

            // The top Channel is ongoing, in the same Space, and on the line above.
            let top = tree
                .top_channel(&x)
                .expect("valid trees have no dangling chains");
            assert!(tree.get(&top).unwrap().is_ongoing());
            assert_eq!(tree.space_of(&top), Some(&node.space));
            assert!(top == x || ancestors.contains(&top));

            for &y in &ids {
                // Ancestors and descendants mirror each other.
                assert_eq!(
                    tree.is_ancestor(&y, &x),
                    tree.descendants(&y).contains(&x),
                    "{y} above {x}"
                );
                // readable_nodes is exactly the set may_read allows.
                assert_eq!(
                    tree.readable_nodes(&x, &links).contains(&y),
                    tree.may_read(&x, &y, &links),
                    "{x} reads {y}"
                );
            }

            // depends_on stays acyclic.
            let out: Vec<&ScopeLink<u32>> = links
                .iter()
                .filter(|l| l.kind == LinkKind::DependsOn && l.from == x)
                .collect();
            for link in out {
                assert!(
                    !depends_on_reaches(&links, &link.to, &x),
                    "cycle through {x}"
                );
            }

            // A roll-up never notifies its source, and never notifies the parent twice.
            let plan = tree.rollup_targets(&x, &links);
            assert_eq!(plan.parent, tree.parent_of(&x));
            for r in &plan.link_recipients {
                assert_ne!(*r, x);
                assert_ne!(Some(*r), plan.parent);
            }
            assert!(
                plan.informs_recipients
                    .iter()
                    .all(|r| plan.link_recipients.contains(r))
            );
            assert!(plan.link_recipients.windows(2).all(|w| w[0] < w[1]));
        }
        // Relates_to links are stored in sorted order.
        assert!(
            links
                .iter()
                .filter(|l| l.kind == LinkKind::RelatesTo)
                .all(|l| l.from < l.to)
        );
    }
    // The generator really grows Subtasks, deep chains and links.
    assert!(
        subtasks > 50 && link_count > 500 && deep > 20,
        "{subtasks} {link_count} {deep}"
    );
}

#[test]
fn moves_accepted_by_validate_parent_keep_the_tree_valid() {
    let mut rng = Rng(42);
    let mut accepted = 0;
    for round in 0..40 {
        let (tree, _) = grow(&mut rng, 30 + round);
        let bounded: Vec<&Node> = tree.nodes().filter(|n| n.is_bounded()).collect();
        if bounded.is_empty() {
            continue;
        }
        let moving = bounded[rng.below(bounded.len())].clone();
        let all: Vec<u32> = tree.nodes().map(|n| n.id).collect();
        let target = all[rng.below(all.len())];
        let ok = tree
            .validate_parent(&moving.id, &Parent::Scope(target), moving.lifetime, None)
            .is_ok();
        if !ok {
            continue;
        }
        accepted += 1;
        let nodes: Vec<Node> = tree
            .nodes()
            .cloned()
            .map(|mut n| {
                if n.id == moving.id {
                    n.parent = Parent::Scope(target);
                }
                n
            })
            .collect();
        let moved = Tree::with_homes(nodes, [(0, 0), (1, 1)]);
        for n in moved.nodes() {
            assert!(moved.depth(&n.id) <= MAX_TREE_DEPTH);
            assert!(!moved.ancestors(&n.id).contains(&n.id));
            assert!(moved.top_channel(&n.id).is_some());
        }
    }
    assert!(accepted > 5, "{accepted} moves accepted");
}

#[test]
fn packed_context_never_overflows_and_is_deterministic() {
    let words = ["ship", "größe", "🚀", "é", "launch notes", "\u{200f}"];
    let mut rng = Rng(7);
    for _ in 0..300 {
        let mut text = |n: usize| -> String {
            (0..n)
                .map(|_| words[rng.below(words.len())])
                .collect::<Vec<_>>()
                .join(" ")
        };
        let card = |id: u32, summary: String, at: i64| CardEntry {
            scope: id,
            name: format!("scope-{id}"),
            summary,
            updated_at: at,
        };
        let own = text(40);
        let parent = text(60);
        let home = text(30);
        let linked: Vec<LinkedCardEntry<u32, i64>> = (0..12)
            .map(|i| LinkedCardEntry {
                card: card(100 + i, text(15), i64::from(i % 4)),
                kind: [LinkKind::DependsOn, LinkKind::Informs, LinkKind::RelatesTo]
                    [usize::try_from(i).unwrap() % 3],
                note: (i % 2 == 0).then(|| text(3)),
            })
            .collect();
        let messages: Vec<ContextMessage> = (0..30)
            .map(|_| ContextMessage {
                author: "Owner".to_owned(),
                text: text(8),
            })
            .collect();
        let input = ContextInput {
            own_card: Some(card(1, own, 3)),
            parent_card: Some(card(2, parent, 2)),
            home_card: Some(card(3, home, 1)),
            anchor_chain: messages[..10].to_vec(),
            linked_cards: linked,
            recent_messages: messages,
        };
        let budget = Budget {
            max_chars: rng.below(3000),
            max_linked_cards: rng.below(10),
            max_anchor_chain: rng.below(10),
            max_recents: rng.below(25),
        };
        let first = assemble_context(&input, &budget);
        assert!(first.text.chars().count() <= budget.max_chars);
        assert!(first.included_linked.len() <= budget.max_linked_cards);
        assert!(first.included_recents <= budget.max_recents);
        let included: BTreeSet<u32> = first.included_linked.iter().copied().collect();
        assert!(
            first
                .overflow_linked
                .iter()
                .all(|id| !included.contains(id))
        );
        assert_eq!(assemble_context(&input, &budget), first);
    }
}
