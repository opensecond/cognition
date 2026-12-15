//! # `opensecond-scope`
//!
//! **Zero-I/O, Space-rooted conversation Scope tree**: ongoing Channels and bounded Threads and
//! Tasks, Scope Cards, typed sideways links, structural read rules, roll-up targets and
//! budgeted boot context packing, written as a short linear textbook in pure Rust.
//!
//! An assistant that lives in many conversations needs a map of them. Without one, every
//! conversation either sees everything (and its prompt fills with noise) or sees nothing (and
//! it asks the person to repeat what another conversation already settled). `opensecond-scope` is
//! that map:
//!
//! 1. **Spaces at the root.** A *Space* holds people, agents and conversations. Every
//!    conversation is a *Scope* inside one Space, and a Scope never crosses Spaces.
//! 2. **Lifetime decides shape.** An *ongoing* Scope (a Channel) has no end and sits directly
//!    under its Space; Channels never nest. A *bounded* Scope (a Thread or a Task) exists to
//!    finish something and always has a parent Scope. A Space may name one Channel its *home*,
//!    where every other Channel's roll-ups land.
//! 3. **Cards, not transcripts.** Each Scope keeps a *Card* of at most
//!    [`CARD_MAX_CHARS`] characters. Other Scopes read the Card, never the whole transcript.
//! 4. **Typed links across the tree.** `depends_on`, `informs` and `relates_to` say which
//!    Scopes wait on, matter to, or share context with which, and who is woken by a roll-up.
//! 5. **A budget for every context.** [`assemble_context`] packs Cards, the anchor chain,
//!    linked Cards and recent messages in a fixed priority order, never over [`Budget`].
//!
//! The crate does no I/O: no filesystem, no network, no clock (times are arguments), no global
//! state. The same inputs always give the same outputs, byte for byte.
//!
//! ---
//!
//! ## Reading Tour (Recommended Order)
//!
//! 1. [`node`] (`src/node.rs`): [`Parent`], [`Lifetime`], [`BoundedKind`] and [`ScopeNode`].
//! 2. [`tree`] (`src/tree.rs`): [`ScopeTree`], home Channels, ancestor and descendant walks,
//!    [`ScopeTree::top_channel`], and the [`ScopeRefusal`] rules for changes.
//! 3. [`card`] (`src/card.rs`): [`validate_card`] and the [`CARD_MAX_CHARS`] limit.
//! 4. [`link`] (`src/link.rs`): [`LinkKind`], the [`LinkEdge`] trait, [`ScopeLink`] and
//!    acyclic `depends_on` validation.
//! 5. [`read`] (`src/read.rs`): [`ScopeTree::may_read`] and
//!    [`ScopeTree::readable_nodes`].
//! 6. [`rollup`] (`src/rollup.rs`): [`ScopeTree::rollup_targets`].
//! 7. [`context`] (`src/context.rs`): [`Budget`], [`ContextInput`] and [`assemble_context`].
//!
//! Then run `cargo run -p opensecond-scope --example walkthrough` to follow one Task from creation
//! to its roll-up and its boot context.
//!
//! ---
//!
//! ## Quick Example
//!
//! ```rust
//! use opensecond_scope::{LinkKind, ScopeNode, ScopeTree};
//!
//! // A personal Space whose home Channel is "main", with a "launch" Channel, a Task in it,
//! // and a Subtask under that Task.
//! let tree: ScopeTree<&str, &str> = ScopeTree::with_homes(
//!     [
//!         ScopeNode::channel("main", "personal"),
//!         ScopeNode::channel("launch", "personal"),
//!         ScopeNode::task("ship-v2", "personal", "launch"),
//!         ScopeNode::task("fix-ci", "personal", "ship-v2"),
//!     ],
//!     [("personal", "main")],
//! );
//!
//! assert_eq!(tree.ancestors(&"fix-ci"), ["ship-v2", "launch", "main"]);
//! assert_eq!(tree.top_channel(&"fix-ci"), Some("launch"));
//! assert!(tree.is_subtask(&"fix-ci"));
//!
//! // Ship v2's outcome matters to "main" directly.
//! let links = [("ship-v2", "main", LinkKind::Informs)];
//! let plan = tree.rollup_targets(&"fix-ci", &links);
//! assert_eq!(plan.parent, Some("ship-v2"));
//! ```

pub mod card;
pub mod context;
pub mod link;
pub mod node;
pub mod read;
pub mod rollup;
pub mod tree;

pub use card::{CARD_MAX_CHARS, CardRefusal, validate_card};
pub use context::{
    AssembledContext, Budget, CardEntry, ContextInput, ContextLabels, ContextMessage,
    DEFAULT_BUDGET_CHARS, LinkedCardEntry, MAX_ANCHOR_REPLY_CHAIN, MAX_LINKED_CARDS,
    MAX_RECENT_MESSAGES, assemble_context, assemble_context_with,
};
pub use link::{
    LINK_NOTE_MAX_CHARS, LinkEdge, LinkKind, LinkRefusal, ScopeLink, depends_on_reaches,
};
pub use node::{BoundedKind, Lifetime, Parent, ScopeNode};
pub use read::ReadRefusal;
pub use rollup::RollupTargets;
pub use tree::{MAX_TREE_DEPTH, ScopeRefusal, ScopeTree};
