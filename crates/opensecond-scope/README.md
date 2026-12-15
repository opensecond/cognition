# `opensecond-scope`

**Zero-I/O, Space-rooted conversation Scope tree**: ongoing Channels and bounded Threads and Tasks, Scope Cards (`<= 1,500` characters), typed sideways links (`depends_on`, `informs`, `relates_to`), structural read rules, roll-up targets, and budgeted boot context packing, generic over the host's own ids.

Companion visual explainer: **[opensecond.github.io/cognition/scope/](https://opensecond.github.io/cognition/scope/)**

---

## Input → What Happens → Output (Before Any Theory)

An assistant keeps a personal Space whose home Channel is `#main`, a `#launch` Channel, a `#garden` Channel, and a team Space with an `#eng` Channel and no home.

- **Input:**
  1. In `#launch` you ask *"Can we ship v2 this week?"*. The assistant opens a Task **Ship v2** from that message and, under it, a Subtask **Fix CI**.
  2. In `#garden` a reply Thread about tomatoes starts.
  3. The team's Task **release-notes** waits on Ship v2, and Ship v2's outcome matters to `#garden` (the demo plot needs the release).
  4. Later, someone tries to put a new Channel inside `#launch`, a team Thread under `#main`, and a link *Ship v2 depends on release-notes*.
  5. Ship v2 finishes. Then a new model session starts in Ship v2 with a 480-character budget.

- **What Happens:**
  1. **Space-rooted tree:** `#launch` and `#garden` sit directly under the personal Space, and `#main` is the home every other Channel rolls up to. Fix CI's ancestors are `[Ship v2, #launch, #main]`, its top Channel is `#launch`, and it is a Subtask.
  2. **Gates:** the nested Channel is refused (`OngoingMustSitUnderSpace`), the team Thread is refused (`CrossSpaceParent`), and the link back is refused (`DependencyCycle`), because release-notes already depends on Ship v2.
  3. **Read rules:** Fix CI may read `#main` and Ship v2 (its tree line), but not `#garden`, the tomatoes Thread or release-notes (no line, no link).
  4. **Roll-up plan:** Ship v2's roll-up goes to its parent `#launch`. `#garden` gets it as a visible event because Ship v2 informs it, and release-notes is woken because it depends on Ship v2.
  5. **Boot context:** the Ship v2 Card, then the `#launch` Card, then the `#main` Card, then the message it branched from, then the linked Cards (the blocker first). No recent messages, because the session's own transcript carries them.

- **Exact Output:**
  - `3` refusals with typed reasons, `0` silent repairs;
  - `1` parent, `1` informs recipient and `2` link wakes in the roll-up plan, nobody notified twice;
  - a boot context of `468` of `480` characters, byte for byte the same on every run.

Run it: `cargo run -p opensecond-scope --example walkthrough`.

---

## Reading Map (Start Here)

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | [`src/node.rs`](src/node.rs) | `Parent` (`Space` or `Scope`), `Lifetime` (`Ongoing` or `Bounded`), `BoundedKind` (`Thread`, `Task`), `ScopeNode` |
| 2 | [`src/tree.rs`](src/tree.rs) | `ScopeTree`, home Channels, `ancestors`, `descendants`, `top_channel`, `inheritance_chain`, and the `ScopeRefusal` gates |
| 3 | [`src/card.rs`](src/card.rs) | Scope Cards and `validate_card` (`CARD_MAX_CHARS` = 1,500 characters) |
| 4 | [`src/link.rs`](src/link.rs) | `LinkKind`, the `LinkEdge` trait, `ScopeLink`, acyclic `depends_on`, sorted `relates_to` |
| 5 | [`src/read.rs`](src/read.rs) | `may_read`, `check_read`, `readable_nodes` |
| 6 | [`src/rollup.rs`](src/rollup.rs) | `rollup_targets`: parent, `informs` recipients, link wakes |
| 7 | [`src/context.rs`](src/context.rs) | `Budget`, `Budget::boot`, `ContextInput`, `ContextLabels`, `assemble_context` |
| 8 | [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | The model, its sources, and where it stops holding |
| 9 | [`docs/ADR-0001-scope-architecture.md`](docs/ADR-0001-scope-architecture.md) | Decisions and accepted trade-offs |
| 10 | [`examples/walkthrough.rs`](examples/walkthrough.rs) | The case above, end to end |

The crate has no Cargo features and no optional adapters: it is the pure core, with `serde` and `thiserror` as its only dependencies. Storage, access control and the model call are the host's.

---

## Quick Usage

```rust
use opensecond_scope::{Budget, LinkKind, Parent, ScopeNode, ScopeTree, Lifetime};

let tree: ScopeTree<&str, u32> = ScopeTree::with_homes(
    [
        ScopeNode::channel(1, "personal"),        // #main, the home
        ScopeNode::channel(2, "personal"),        // #launch
        ScopeNode::task(10, "personal", 2),       // Ship v2
        ScopeNode::task(11, "personal", 10),      // Fix CI
    ],
    [("personal", 1)],
);

assert_eq!(tree.ancestors(&11), vec![10, 2, 1]);
assert_eq!(tree.top_channel(&11), Some(2));
assert!(tree
    .validate_new_scope(&"personal", &Parent::Scope(2), Lifetime::Ongoing)
    .is_err()); // Channels never nest

let links = [(10, 2, LinkKind::Informs)];
assert_eq!(tree.rollup_targets(&11, &links).parent, Some(10));
assert_eq!(Budget::boot().max_recents, 0);
```

## Adapting it to a host

- **Ids:** `ScopeTree<Sp, Sc, M>` takes any `Ord + Clone` Space and Scope ids, and any anchor message id (`M` defaults to `u64`).
- **Links:** implement `LinkEdge<Sc>` for your stored link rows, so the tree reads them in place.
- **Timestamps:** `CardEntry<Sc, T>` takes any `Ord` timestamp; only its order is used.
- **Wording:** `assemble_context_with` takes your own `ContextLabels`, so an existing prompt keeps its exact bytes.
- **Access:** `may_read` is structural only. Combine it with your access check (for example, that everyone who can view the reading Scope can also view the source) before you pack context.

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE).
