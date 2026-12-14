//! Step 7 of the reading tour: packing a Scope's context under a budget.
//!
//! When a session starts in a Scope (or restarts after compaction), the model needs to know
//! where it is: its own Card, the Cards above it, the message it branched from, the Scopes it
//! is linked to, and, sometimes, the last few messages. [`assemble_context`] packs those into one
//! block of text that never goes over a character [`Budget`], in a fixed priority order:
//!
//! 1. its own Card, then its parent's Card, then its Space's home Card (each once);
//! 2. the anchor message chain it branched from (newest kept);
//! 3. linked Cards: `depends_on` first, then `informs`, then `relates_to`, newest first, up to
//!    [`Budget::max_linked_cards`]; the rest are listed by name;
//! 4. recent messages of its own (newest kept, shown oldest first).
//!
//! A **boot** context ([`Budget::boot`]) leaves out recent messages: the session's own
//! transcript follows it, so repeating messages would only spend the budget twice.
//!
//! The output is deterministic: the same inputs give the same bytes, which keeps a cached
//! prompt prefix valid.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::link::LinkKind;

/// Default total character budget for an assembled context.
pub const DEFAULT_BUDGET_CHARS: usize = 8000;

/// Default number of linked Cards packed in full.
pub const MAX_LINKED_CARDS: usize = 8;

/// Default number of messages kept from an anchor's reply chain.
pub const MAX_ANCHOR_REPLY_CHAIN: usize = 8;

/// Default number of the Scope's own recent messages kept.
pub const MAX_RECENT_MESSAGES: usize = 20;

/// Limits for one assembled context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// Maximum total length of the text, in characters.
    pub max_chars: usize,
    /// Linked Cards packed in full; the rest are listed by name.
    pub max_linked_cards: usize,
    /// Messages kept from the anchor's reply chain.
    pub max_anchor_chain: usize,
    /// The Scope's own recent messages kept.
    pub max_recents: usize,
}

impl Budget {
    /// The default budget for a session's first turn: everything but recent messages, which the
    /// session's own transcript already carries.
    #[must_use]
    pub const fn boot() -> Self {
        Self {
            max_chars: DEFAULT_BUDGET_CHARS,
            max_linked_cards: MAX_LINKED_CARDS,
            max_anchor_chain: MAX_ANCHOR_REPLY_CHAIN,
            max_recents: 0,
        }
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_chars: DEFAULT_BUDGET_CHARS,
            max_linked_cards: MAX_LINKED_CARDS,
            max_anchor_chain: MAX_ANCHOR_REPLY_CHAIN,
            max_recents: MAX_RECENT_MESSAGES,
        }
    }
}

/// One Scope's Card, as the host read it. `T` is the host's timestamp type (any `Ord` type).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardEntry<Sc, T> {
    /// The Scope the Card belongs to.
    pub scope: Sc,
    /// The Scope's display name.
    pub name: String,
    /// The Card text.
    pub summary: String,
    /// When the Card (or the link to it) last changed.
    pub updated_at: T,
}

/// A linked Scope's Card, with the link's kind and note.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkedCardEntry<Sc, T> {
    /// The linked Scope's Card.
    pub card: CardEntry<Sc, T>,
    /// How the Scopes are linked.
    pub kind: LinkKind,
    /// The link's note, if any.
    pub note: Option<String>,
}

/// One short chat line for an anchor chain or the recent messages.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextMessage {
    /// Who said it, as the host labels speakers.
    pub author: String,
    /// What was said.
    pub text: String,
}

/// Everything the host gathered for [`assemble_context`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextInput<Sc, T> {
    /// The Scope's own Card.
    pub own_card: Option<CardEntry<Sc, T>>,
    /// The parent's Card (skipped when it is the Scope's own).
    pub parent_card: Option<CardEntry<Sc, T>>,
    /// The Space's home Card (skipped when it is the own or the parent Card).
    pub home_card: Option<CardEntry<Sc, T>>,
    /// The anchor message and the parent messages it replies to, oldest first.
    pub anchor_chain: Vec<ContextMessage>,
    /// Cards of directly linked Scopes.
    pub linked_cards: Vec<LinkedCardEntry<Sc, T>>,
    /// The Scope's recent messages, oldest first.
    pub recent_messages: Vec<ContextMessage>,
}

impl<Sc, T> Default for ContextInput<Sc, T> {
    fn default() -> Self {
        Self {
            own_card: None,
            parent_card: None,
            home_card: None,
            anchor_chain: Vec::new(),
            linked_cards: Vec::new(),
            recent_messages: Vec::new(),
        }
    }
}

/// The packed text and what made it in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledContext<Sc> {
    /// The block, ready to put in a prompt (empty when nothing fits or nothing was given).
    pub text: String,
    /// Linked Scopes whose full Cards made it in, in packing order.
    pub included_linked: Vec<Sc>,
    /// Linked Scopes left out or listed by name only.
    pub overflow_linked: Vec<Sc>,
    /// How many recent messages made it in.
    pub included_recents: usize,
}

impl<Sc> Default for AssembledContext<Sc> {
    fn default() -> Self {
        Self {
            text: String::new(),
            included_linked: Vec::new(),
            overflow_linked: Vec::new(),
            included_recents: 0,
        }
    }
}

/// The section headings [`assemble_context_with`] writes. Each is followed by a colon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextLabels {
    /// Before the Scope's own Card, followed by its name in brackets.
    pub own: &'static str,
    /// Before the parent's Card, followed by its name in brackets.
    pub parent: &'static str,
    /// Before the Space's home Card.
    pub home: &'static str,
    /// Before the anchor message chain.
    pub anchor_chain: &'static str,
    /// Before the linked Cards.
    pub linked: &'static str,
    /// Before the names of linked Scopes that did not fit.
    pub other_linked: &'static str,
    /// Before the recent messages.
    pub recents: &'static str,
}

impl ContextLabels {
    /// The crate's own wording.
    pub const SCOPES: Self = Self {
        own: "This scope's card",
        parent: "Parent scope's card",
        home: "Home channel card",
        anchor_chain: "Anchor message chain",
        linked: "Linked scopes",
        other_linked: "Other linked scopes",
        recents: "Recent conversation",
    };
}

impl Default for ContextLabels {
    fn default() -> Self {
        Self::SCOPES
    }
}

/// Packs a Scope's context within `budget`, with [`ContextLabels::SCOPES`].
#[must_use]
pub fn assemble_context<Sc: Ord + Clone, T: Ord>(
    input: &ContextInput<Sc, T>,
    budget: &Budget,
) -> AssembledContext<Sc> {
    assemble_context_with(input, budget, &ContextLabels::SCOPES)
}

/// Packs a Scope's context within `budget`, with the host's own section headings.
///
/// The text never has more than `budget.max_chars` characters. Cards are clipped with `...` when
/// they do not fit; message lines and linked Cards are kept whole or left out.
#[must_use]
pub fn assemble_context_with<Sc: Ord + Clone, T: Ord>(
    input: &ContextInput<Sc, T>,
    budget: &Budget,
    labels: &ContextLabels,
) -> AssembledContext<Sc> {
    let mut out = AssembledContext::default();
    if budget.max_chars == 0 {
        return out;
    }
    let mut writer = BudgetWriter::new(budget.max_chars);

    let own_scope = input.own_card.as_ref().map(|c| &c.scope);
    let parent = input
        .parent_card
        .as_ref()
        .filter(|c| Some(&c.scope) != own_scope);
    let parent_scope = parent.map(|c| &c.scope);

    if let Some(own) = &input.own_card {
        writer.push_clipped(&format!(
            "{} ({}):\n{}",
            labels.own,
            own.name,
            own.summary.trim()
        ));
    }
    if let Some(parent) = parent {
        writer.push_clipped(&format!(
            "{} ({}):\n{}",
            labels.parent,
            parent.name,
            parent.summary.trim()
        ));
    }
    if let Some(home) = input
        .home_card
        .as_ref()
        .filter(|c| Some(&c.scope) != own_scope && Some(&c.scope) != parent_scope)
    {
        writer.push_clipped(&format!("{}:\n{}", labels.home, home.summary.trim()));
    }

    append_lines(
        &mut writer,
        labels.anchor_chain,
        &input.anchor_chain,
        budget.max_anchor_chain,
    );
    append_linked_cards(&mut writer, &input.linked_cards, budget, labels, &mut out);
    out.included_recents = append_lines(
        &mut writer,
        labels.recents,
        &input.recent_messages,
        budget.max_recents,
    );

    out.text = writer.finish();
    out
}

/// Adds a headed section of the newest `max` message lines that fit whole; returns how many.
fn append_lines(
    writer: &mut BudgetWriter,
    label: &str,
    messages: &[ContextMessage],
    max: usize,
) -> usize {
    if messages.is_empty() || max == 0 {
        return 0;
    }
    let header = format!("{label}:");
    let sep = if writer.is_empty() { 0 } else { 2 };
    let header_cost = sep + header.chars().count();
    if writer.remaining() <= header_cost {
        return 0;
    }
    let avail_for_lines = writer.remaining() - header_cost;
    let start = messages.len().saturating_sub(max);
    let lines: Vec<String> = messages[start..]
        .iter()
        .map(|m| format!("- {}: {}", m.author, m.text.trim()))
        .collect();
    let fitted = fit_tail_lines(&lines, avail_for_lines);
    let count = fitted.len();
    if !fitted.is_empty() {
        let section = format!("{header}\n{}", fitted.join("\n"));
        let _ = writer.push_exact(&section);
    }
    count
}

fn append_linked_cards<Sc: Ord + Clone, T: Ord>(
    writer: &mut BudgetWriter,
    linked_cards: &[LinkedCardEntry<Sc, T>],
    budget: &Budget,
    labels: &ContextLabels,
    out: &mut AssembledContext<Sc>,
) {
    if linked_cards.is_empty() {
        return;
    }
    let sorted = sort_and_dedupe_links(linked_cards);
    let header = format!("{}:", labels.linked);
    let header_cost = usize::from(!writer.is_empty()) * 2 + header.chars().count();
    let mut section_chars = 0usize;
    let mut rendered_cards = Vec::new();
    let mut overflow_names = Vec::new();

    for entry in sorted {
        if out.included_linked.len() < budget.max_linked_cards {
            let block = format_linked_card(entry);
            let added = if rendered_cards.is_empty() {
                header_cost + 1 + block.chars().count()
            } else {
                1 + block.chars().count()
            };
            if section_chars + added <= writer.remaining() {
                out.included_linked.push(entry.card.scope.clone());
                section_chars += added;
                rendered_cards.push(block);
                continue;
            }
        }
        out.overflow_linked.push(entry.card.scope.clone());
        overflow_names.push(format!("{} [{}]", entry.card.name, entry.kind));
    }

    if !rendered_cards.is_empty() {
        let section = format!("{header}\n{}", rendered_cards.join("\n"));
        let _ = writer.push_exact(&section);
    }

    let mut names = overflow_names;
    while !names.is_empty() {
        let line = format!("{}: {}", labels.other_linked, names.join(", "));
        if writer.push_exact(&line) {
            break;
        }
        names.pop();
    }
}

/// Blockers first, then newest first, then by id; one entry per linked Scope.
fn sort_and_dedupe_links<Sc: Ord + Clone, T: Ord>(
    entries: &[LinkedCardEntry<Sc, T>],
) -> Vec<&LinkedCardEntry<Sc, T>> {
    let mut sorted: Vec<&LinkedCardEntry<Sc, T>> = entries.iter().collect();
    sorted.sort_by(|a, b| {
        a.kind
            .priority()
            .cmp(&b.kind.priority())
            .then_with(|| b.card.updated_at.cmp(&a.card.updated_at))
            .then_with(|| a.card.scope.cmp(&b.card.scope))
    });
    let mut seen = BTreeSet::new();
    sorted.retain(|entry| seen.insert(entry.card.scope.clone()));
    sorted
}

fn format_linked_card<Sc, T>(entry: &LinkedCardEntry<Sc, T>) -> String {
    let note = entry
        .note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(String::new, |s| format!(" — {s}"));
    format!(
        "- {} [{}]{note}: {}",
        entry.card.name,
        entry.kind,
        entry.card.summary.trim()
    )
}

/// Takes as many whole lines from the end of `lines` as fit in `budget` characters, counting a
/// `\n` before each, and returns them oldest first.
fn fit_tail_lines(lines: &[String], budget: usize) -> Vec<String> {
    let mut used = 0usize;
    let mut kept = Vec::new();
    for line in lines.iter().rev() {
        let cost = 1 + line.chars().count();
        if used + cost > budget {
            break;
        }
        used += cost;
        kept.push(line.clone());
    }
    kept.reverse();
    kept
}

/// Cuts `text` to `max_chars` characters, ending with `...` when it had to cut.
fn clip_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let mut clipped: String = text.chars().take(max_chars - 3).collect();
    clipped.push_str("...");
    clipped
}

/// Appends sections separated by a blank line, never going over `max_chars` characters.
struct BudgetWriter {
    max_chars: usize,
    buf: String,
    used_chars: usize,
}

impl BudgetWriter {
    const fn new(max_chars: usize) -> Self {
        Self {
            max_chars,
            buf: String::new(),
            used_chars: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    const fn remaining(&self) -> usize {
        self.max_chars.saturating_sub(self.used_chars)
    }

    /// Adds `section` whole, or nothing; returns whether it was added.
    fn push_exact(&mut self, section: &str) -> bool {
        let sep = if self.buf.is_empty() { 0 } else { 2 };
        let section_chars = section.chars().count();
        if sep + section_chars > self.remaining() {
            return false;
        }
        if sep > 0 {
            self.buf.push_str("\n\n");
        }
        self.buf.push_str(section);
        self.used_chars += sep + section_chars;
        true
    }

    /// Adds as much of `section` as fits, clipped with `...`.
    fn push_clipped(&mut self, section: &str) {
        let sep = if self.buf.is_empty() { 0 } else { 2 };
        if self.remaining() <= sep {
            return;
        }
        let clipped = clip_chars(section, self.remaining() - sep);
        let clipped_chars = clipped.chars().count();
        if clipped_chars == 0 {
            return;
        }
        if sep > 0 {
            self.buf.push_str("\n\n");
        }
        self.buf.push_str(&clipped);
        self.used_chars += sep + clipped_chars;
    }

    fn finish(self) -> String {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(id: u32, name: &str, summary: &str, at: i64) -> CardEntry<u32, i64> {
        CardEntry {
            scope: id,
            name: name.to_owned(),
            summary: summary.to_owned(),
            updated_at: at,
        }
    }

    fn line(author: &str, text: &str) -> ContextMessage {
        ContextMessage {
            author: author.to_owned(),
            text: text.to_owned(),
        }
    }

    fn busy_input() -> ContextInput<u32, i64> {
        let linked = (0..10)
            .map(|i| LinkedCardEntry {
                card: card(
                    100 + i,
                    &format!("Peer {i}"),
                    &format!("Summary {i}"),
                    10 + i64::from(i),
                ),
                kind: match i {
                    0..=2 => LinkKind::RelatesTo,
                    3..=5 => LinkKind::Informs,
                    _ => LinkKind::DependsOn,
                },
                note: (i == 9).then(|| "blocking".to_owned()),
            })
            .collect();
        ContextInput {
            own_card: Some(card(10, "Thread", "Current task goal", 50)),
            parent_card: Some(card(1, "Home", "Top supervisor card", 40)),
            home_card: Some(card(1, "Home", "Top supervisor card", 40)),
            anchor_chain: vec![
                line("Owner", "Original thread question"),
                line("Assistant", "Anchor answer"),
            ],
            linked_cards: linked,
            recent_messages: (1..=25)
                .map(|n| line("Owner", &format!("Recent line {n}")))
                .collect(),
        }
    }

    #[test]
    fn packs_in_priority_order_and_respects_every_limit() {
        let ctx = assemble_context(&busy_input(), &Budget::default());
        assert!(ctx.text.chars().count() <= DEFAULT_BUDGET_CHARS);
        assert_eq!(ctx.text.matches("Top supervisor card").count(), 1);
        assert!(
            ctx.text
                .starts_with("This scope's card (Thread):\nCurrent task goal")
        );
        assert!(ctx.text.contains("Parent scope's card (Home):"));
        assert!(!ctx.text.contains("Home channel card"));
        assert_eq!(
            ctx.included_linked,
            vec![109, 108, 107, 106, 105, 104, 103, 102]
        );
        assert_eq!(ctx.overflow_linked, vec![101, 100]);
        assert!(
            ctx.text
                .contains("Other linked scopes: Peer 1 [relates_to], Peer 0 [relates_to]")
        );
        assert!(
            ctx.text
                .contains("- Peer 9 [depends_on] — blocking: Summary 9")
        );
        assert_eq!(ctx.included_recents, MAX_RECENT_MESSAGES);
        assert!(!ctx.text.contains("Recent line 5\n"));
        let pos6 = ctx.text.find("Recent line 6").unwrap();
        let pos25 = ctx.text.find("Recent line 25").unwrap();
        assert!(pos6 < pos25);
        // Sections appear in priority order.
        let anchor = ctx.text.find("Anchor message chain:").unwrap();
        let linked = ctx.text.find("Linked scopes:").unwrap();
        let recents = ctx.text.find("Recent conversation:").unwrap();
        assert!(anchor < linked && linked < recents);
    }

    #[test]
    fn home_card_shows_when_it_is_neither_own_nor_parent() {
        let input = ContextInput {
            own_card: Some(card(11, "Subtask", "Fix the flaky test", 3)),
            parent_card: Some(card(10, "Task", "Ship v2", 2)),
            home_card: Some(card(1, "Main", "Everything in flight", 1)),
            ..ContextInput::default()
        };
        let ctx = assemble_context(&input, &Budget::default());
        assert_eq!(
            ctx.text,
            "This scope's card (Subtask):\nFix the flaky test\n\n\
             Parent scope's card (Task):\nShip v2\n\n\
             Home channel card:\nEverything in flight"
        );
        // A parent Card that is the Scope's own is skipped, and so is a home Card equal to it.
        let same = ContextInput {
            own_card: Some(card(1, "Main", "Everything in flight", 1)),
            parent_card: Some(card(1, "Main", "Everything in flight", 1)),
            home_card: Some(card(1, "Main", "Everything in flight", 1)),
            ..ContextInput::default()
        };
        let ctx = assemble_context(&same, &Budget::default());
        assert_eq!(ctx.text, "This scope's card (Main):\nEverything in flight");
    }

    #[test]
    fn boot_budget_leaves_out_recent_messages() {
        let ctx = assemble_context(&busy_input(), &Budget::boot());
        assert_eq!(ctx.included_recents, 0);
        assert!(!ctx.text.contains("Recent conversation"));
        assert_eq!(ctx.included_linked.len(), MAX_LINKED_CARDS);
        assert_eq!(Budget::boot().max_chars, Budget::default().max_chars);
    }

    #[test]
    fn host_labels_replace_the_headings() {
        let labels = ContextLabels {
            own: "This node's card",
            parent: "Parent node's card",
            home: "Main card",
            anchor_chain: "Anchor message chain",
            linked: "Linked nodes",
            other_linked: "Other linked nodes",
            recents: "Recent conversation",
        };
        let ctx = assemble_context_with(&busy_input(), &Budget::default(), &labels);
        assert!(ctx.text.starts_with("This node's card (Thread):"));
        assert!(ctx.text.contains("\n\nLinked nodes:\n- Peer 9"));
        assert!(ctx.text.contains("Other linked nodes: Peer 1 [relates_to]"));
        assert_eq!(ContextLabels::default(), ContextLabels::SCOPES);
    }

    #[test]
    fn tight_and_zero_budgets_never_overflow() {
        let wide = ContextInput {
            own_card: Some(card(2, "Ü", &"🚀".repeat(500), 1)),
            parent_card: Some(card(1, "Main", &"é".repeat(500), 1)),
            ..ContextInput::default()
        };
        for max_chars in [1, 2, 3, 4, 5, 30, 120, 503, 1000] {
            let budget = Budget {
                max_chars,
                ..Budget::default()
            };
            let ctx = assemble_context(&wide, &budget);
            assert!(ctx.text.chars().count() <= max_chars, "{max_chars}");
            let busy = assemble_context(&busy_input(), &budget);
            assert!(busy.text.chars().count() <= max_chars, "{max_chars}");
        }
        let narrow = assemble_context(
            &wide,
            &Budget {
                max_chars: 120,
                ..Budget::default()
            },
        );
        assert!(narrow.text.ends_with("..."));
        let zero = Budget {
            max_chars: 0,
            ..Budget::default()
        };
        assert_eq!(
            assemble_context(&busy_input(), &zero),
            AssembledContext::default()
        );
        let empty: ContextInput<u32, i64> = ContextInput::default();
        assert_eq!(
            assemble_context(&empty, &Budget::default()),
            AssembledContext::default()
        );
    }

    #[test]
    fn linked_cards_dedupe_and_overflow_by_budget() {
        let input = ContextInput {
            linked_cards: vec![
                LinkedCardEntry {
                    card: card(5, "Old", "older card", 1),
                    kind: LinkKind::RelatesTo,
                    note: None,
                },
                LinkedCardEntry {
                    card: card(5, "New", "same scope, stronger link", 2),
                    kind: LinkKind::DependsOn,
                    note: Some("   ".to_owned()),
                },
                LinkedCardEntry {
                    card: card(6, "Big", &"x".repeat(200), 3),
                    kind: LinkKind::Informs,
                    note: None,
                },
            ],
            ..ContextInput::default()
        };
        let ctx = assemble_context(
            &input,
            &Budget {
                max_chars: 120,
                ..Budget::default()
            },
        );
        assert_eq!(ctx.included_linked, vec![5]);
        assert_eq!(ctx.overflow_linked, vec![6]);
        assert_eq!(
            ctx.text,
            "Linked scopes:\n- New [depends_on]: same scope, stronger link\n\n\
             Other linked scopes: Big [informs]"
        );
        let none = Budget {
            max_linked_cards: 0,
            ..Budget::default()
        };
        let ctx = assemble_context(&input, &none);
        assert_eq!(ctx.included_linked, Vec::<u32>::new());
        assert_eq!(ctx.overflow_linked, vec![5, 6]);
        assert_eq!(
            ctx.text,
            "Other linked scopes: New [depends_on], Big [informs]"
        );
    }

    #[test]
    fn anchor_chain_keeps_the_newest_lines() {
        let input: ContextInput<u32, i64> = ContextInput {
            anchor_chain: (1..=12).map(|n| line("Owner", &format!("a{n}"))).collect(),
            ..ContextInput::default()
        };
        let ctx = assemble_context(&input, &Budget::default());
        assert!(ctx.text.starts_with("Anchor message chain:\n- Owner: a5\n"));
        assert!(ctx.text.ends_with("- Owner: a12"));
        let off = Budget {
            max_anchor_chain: 0,
            ..Budget::default()
        };
        assert_eq!(assemble_context(&input, &off).text, "");
    }

    #[test]
    fn clipping_counts_characters() {
        assert_eq!(clip_chars("abcdef", 6), "abcdef");
        assert_eq!(clip_chars("abcdef", 5), "ab...");
        assert_eq!(clip_chars("abcdef", 3), "abc");
        assert_eq!(clip_chars("ééééé", 4), "é...");
        assert_eq!(clip_chars("abc", 0), "");
    }

    #[test]
    fn context_round_trips_through_json() {
        let ctx = assemble_context(&busy_input(), &Budget::boot());
        let json = serde_json::to_string(&ctx).unwrap();
        let back: AssembledContext<u32> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ctx);
        let budget: Budget =
            serde_json::from_str(&serde_json::to_string(&Budget::boot()).unwrap()).unwrap();
        assert_eq!(budget, Budget::boot());
    }
}
