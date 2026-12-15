//! One week of a personal assistant's conversations, traced through every layer of
//! `opensecond-scope`:
//!
//! 1. A personal Space with a home Channel `#main`, a `#launch` Channel and a `#garden`
//!    Channel, plus a team Space with no home.
//! 2. A Task "Ship v2" in `#launch`, a Subtask "Fix CI" under it, and a reply Thread in
//!    `#garden`.
//! 3. The gates refuse a nested Channel, a Thread in another Space and a 17th level.
//! 4. Typed links: "Ship v2" informs `#garden` ("the demo plot needs the release"), and a
//!    team Task depends on "Ship v2". A link back would close a cycle and is refused.
//! 5. "Fix CI" may read `#main` and "Ship v2", but not the `#garden` Thread.
//! 6. "Ship v2" finishes: its roll-up plan.
//! 7. A new session starts in "Ship v2": its boot context, packed under a tight budget, with
//!    only the Cards it may read.

use opensecond_scope::{
    Budget, CardEntry, ContextInput, ContextMessage, Lifetime, LinkKind, LinkedCardEntry, Parent,
    ScopeLink, ScopeNode, ScopeTree, assemble_context, validate_card,
};

type Tree = ScopeTree<&'static str, &'static str>;
type Node = ScopeNode<&'static str, &'static str>;

const ME: &str = "personal";
const TEAM: &str = "team";

fn rule(title: &str) {
    println!("\n--- {title} ---");
}

fn build() -> Tree {
    Tree::with_homes(
        [
            Node::channel("main", ME),
            Node::channel("launch", ME),
            Node::channel("garden", ME),
            Node::task("ship-v2", ME, "launch").with_anchor(101),
            Node::task("fix-ci", ME, "ship-v2"),
            Node::thread("tomatoes", ME, "garden").with_anchor(204),
            Node::channel("eng", TEAM),
            Node::task("release-notes", TEAM, "eng"),
        ],
        [(ME, "main")],
    )
}

fn main() {
    println!("========================================================================");
    println!("  opensecond-scope :: one week of Space-rooted conversations");
    println!("========================================================================");

    let tree = build();
    show_tree(&tree);
    show_gates(&tree);
    let links = add_links(&tree);
    show_reads(&tree, &links);
    show_rollup(&tree, &links);
    show_boot_context(&tree, &links);
}

fn show_tree(tree: &Tree) {
    rule("1-2. The tree");
    for space in [ME, TEAM] {
        println!(
            "Space {space:<8} home={:<6} channels={:?}",
            tree.home_of(&space).copied().unwrap_or("-"),
            tree.channels(&space)
        );
    }
    for id in ["launch", "ship-v2", "fix-ci", "tomatoes", "release-notes"] {
        println!(
            "{id:<14} ancestors={:<30} top channel={:<7} subtask={}",
            format!("{:?}", tree.ancestors(&id)),
            tree.top_channel(&id).unwrap_or("-"),
            tree.is_subtask(&id)
        );
    }
}

fn show_gates(tree: &Tree) {
    rule("3. The gates");
    let task = Lifetime::Bounded(opensecond_scope::BoundedKind::Task);
    let thread = Lifetime::Bounded(opensecond_scope::BoundedKind::Thread);
    println!(
        "new Channel under #launch      -> {:?}",
        tree.validate_new_scope(&ME, &Parent::Scope("launch"), Lifetime::Ongoing)
    );
    println!(
        "new Thread in team under #main -> {:?}",
        tree.validate_new_scope(&TEAM, &Parent::Scope("main"), thread)
    );
    println!(
        "new Subtask under Fix CI       -> {:?}",
        tree.validate_new_scope(&ME, &Parent::Scope("fix-ci"), task)
    );
    println!(
        "move Ship v2 under #garden     -> {:?}",
        tree.validate_parent(&"ship-v2", &Parent::Scope("garden"), task, Some(&"launch"))
    );
}

fn add_links(tree: &Tree) -> Vec<ScopeLink<&'static str>> {
    rule("4. Typed links");
    let mut links: Vec<ScopeLink<&'static str>> = Vec::new();
    for (from, to, kind, note) in [
        (
            "ship-v2",
            "garden",
            LinkKind::Informs,
            Some("the demo plot needs the release"),
        ),
        ("release-notes", "ship-v2", LinkKind::DependsOn, None),
        ("tomatoes", "launch", LinkKind::RelatesTo, Some("  ")),
    ] {
        let link = tree
            .validate_link(&from, &to, kind, note, &links)
            .expect("valid link");
        println!(
            "stored {} --{}--> {} note={:?}",
            link.from, link.kind, link.to, link.note
        );
        links.push(link);
    }
    println!(
        "ship-v2 depends_on release-notes -> {:?}",
        tree.validate_link(
            &"ship-v2",
            &"release-notes",
            LinkKind::DependsOn,
            None,
            &links
        )
        .map(|_| ())
    );
    links
}

fn show_reads(tree: &Tree, links: &[ScopeLink<&'static str>]) {
    rule("5. Who may read whom");
    for target in ["main", "ship-v2", "garden", "tomatoes", "release-notes"] {
        println!(
            "fix-ci reads {target:<14} -> {:?}",
            tree.check_read(&"fix-ci", &target, links)
        );
    }
    println!(
        "ship-v2 may read {:?}",
        tree.readable_nodes(&"ship-v2", links)
    );
}

fn show_rollup(tree: &Tree, links: &[ScopeLink<&'static str>]) {
    rule("6. Ship v2 is done: the roll-up plan");
    let plan = tree.rollup_targets(&"ship-v2", links);
    println!("parent (visible roll-up)   : {:?}", plan.parent);
    println!("informs (visible + woken)  : {:?}", plan.informs_recipients);
    println!("woken by a link event      : {:?}", plan.link_recipients);
    println!(
        "#launch rolls up to        : {:?}",
        tree.rollup_targets(&"launch", links).parent
    );
}

fn show_boot_context(tree: &Tree, links: &[ScopeLink<&'static str>]) {
    rule("7. Boot context for a new session in Ship v2");
    let card = |scope: &'static str, name: &str, summary: &str, at: u32| CardEntry {
        scope,
        name: name.to_owned(),
        summary: validate_card(summary).expect("card fits"),
        updated_at: at,
    };
    let input = ContextInput {
        own_card: Some(card(
            "ship-v2",
            "Ship v2",
            "Release v2 on Friday. Blocked on CI only: the macOS job times out on the cache step.",
            4,
        )),
        parent_card: Some(card(
            "launch",
            "launch",
            "Launch plan for v2: release, notes, demo.",
            2,
        )),
        home_card: Some(card(
            "main",
            "main",
            "This week: ship v2, plant tomatoes.",
            1,
        )),
        anchor_chain: vec![ContextMessage {
            author: "Owner".to_owned(),
            text: "Can we ship v2 this week?".to_owned(),
        }],
        linked_cards: vec![
            LinkedCardEntry {
                card: card("garden", "garden", "Spring planting plan.", 3),
                kind: LinkKind::Informs,
                note: Some("the demo plot needs the release".to_owned()),
            },
            LinkedCardEntry {
                card: card(
                    "release-notes",
                    "release-notes",
                    "Draft ready; waits on the final build number.",
                    5,
                ),
                kind: LinkKind::DependsOn,
                note: None,
            },
        ],
        recent_messages: vec![ContextMessage {
            author: "Assistant".to_owned(),
            text: "The cache step took 41 minutes again.".to_owned(),
        }],
    };
    // Every linked Card must be one this Scope may read.
    for linked in &input.linked_cards {
        assert!(tree.may_read(&"ship-v2", &linked.card.scope, links));
    }
    let budget = Budget {
        max_chars: 480,
        ..Budget::boot()
    };
    let boot = assemble_context(&input, &budget);
    println!("{}", boot.text);
    println!(
        "\n[{} of {} characters; linked in full: {:?}; recent messages: {}]",
        boot.text.chars().count(),
        budget.max_chars,
        boot.included_linked,
        boot.included_recents
    );
}
