# Concepts, Foundations, and Failure Modes in `opensecond-scope`

An assistant that lives in many conversations at once has the same problem a team has in a busy chat workspace: each conversation needs enough of the others to avoid asking twice, and not so much that its prompt fills with noise. `opensecond-scope` is the map that decides what is near what. It does not decide what anyone is *allowed* to see; that is access control, and it stays with the host.

---

## 1. Spaces and Scopes

A **Space** is a container for people, agents and conversations: one person's own work, a team, an outside agent's area. It is the boundary for membership and memory. A **Scope** is one conversation inside exactly one Space. A Scope never moves to another Space, and nothing in the tree links a Scope to a parent in another Space.

The tree is **rooted at Spaces**. That replaces a design with one forced root conversation ("Main") that everything hangs under. With one root, a second Space has nowhere to go, and every conversation inherits the root's context whether it should or not.

---

## 2. Lifetime decides shape

Every Scope has a **lifetime**:

| Lifetime | User-facing word | Sits under | Can nest? |
| --- | --- | --- | --- |
| ongoing | Channel | its Space | never: Channels are flat |
| bounded, no task | Thread | a parent Scope in the same Space | yes |
| bounded, with a task | Task (a Subtask under a Task) | a parent Scope in the same Space | yes |

The rule follows how chat workspaces work in practice (Slack, Zulip and Matrix all keep channels flat and put depth in threads): an ongoing conversation is a *place*, and places do not nest; a bounded conversation is an *errand*, and errands split into smaller errands. Keeping Channels flat bounds the depth of the ancestor walk by the depth of the errand tree, not by how people chose to organize their sidebar.

A Space may name one Channel its **home**. In a personal assistant, that is the main conversation. The home Channel is the implicit parent of every other Channel of its Space for upward walks, so every Channel's roll-ups end up there. A Space with no home (a team Space, say) has flat roots: a Channel's roll-ups go nowhere above it.

**Depth.** No Scope may have more than `MAX_TREE_DEPTH = 16` ancestors (the home counts). A move counts the whole subtree it carries, so moving a deep Task under another deep Task is refused even though each tree is fine alone.

**Stored data is not trusted.** Building a tree never fails: an old row may name a missing parent, or a bug may have written a cycle. Every walk keeps a seen-set and stops on a repeat, so a corrupt row cannot hang a request. The `validate_*` methods are the gate for new changes, and they refuse anything that breaks the rules.

---

## 3. Cards: the unit of shared context

Each Scope keeps a **Card**: at most `1,500` characters saying its goal, what is decided and what is open. Other Scopes read the Card, never the transcript. Three reasons:

1. **Cost.** A Card is bounded; a transcript is not.
2. **Quality.** Long, loosely related context lowers answer quality well before the window is full ("lost in the middle", Liu et al. 2023; context rot). A Card is the summary the owner of the conversation chose, not a guess by a compressor.
3. **A clean boundary.** A fresh session can start from the Card and the messages after it, so nothing older than the Card has to be replayed.

The limit counts Unicode scalar values, not bytes, so a Card in Arabic or with emoji gets the same room as one in English.

---

## 4. Typed sideways links

The tree says who is above whom. Work also crosses it, so Scopes can be **linked**:

| Kind | Reads as | A roll-up from... wakes |
| --- | --- | --- |
| `depends_on` | `from` waits on `to` | `to` wakes `from` |
| `informs` | `from` matters to `to` | `from` wakes `to`, and `to` sees it |
| `relates_to` | the two share context | nobody |

`depends_on` must stay **acyclic**: two Scopes waiting on each other wait forever. The check is a depth-first search from the new target back to the new source over existing `depends_on` edges, `O(V + E)` per insert; it tolerates cyclic stored data by marking visited nodes. `informs` may form cycles (two Channels can matter to each other), and `relates_to` is symmetric, so it is stored with sorted endpoints and can never appear twice.

---

## 5. Read rules

A Scope may read: itself; every ancestor; every descendant; every Scope it shares a link with, in either direction. That is the **structural** answer: "are these conversations connected?" A host must combine it with its access answer before packing context. A sound combination is **audience containment**: a source Scope may feed a reader only when everyone who can view the reader can also view the source (`viewers(source) ⊇ viewers(reader)`). Otherwise a private conversation's Card could reach people outside it through a public one. The crate leaves this out on purpose: it does not know about people.

---

## 6. Roll-ups

When a bounded Scope finishes, blocks, asks, or moves a plan step, it sends a short **roll-up** upward. The plan (`rollup_targets`) is:

- the **parent** gets a visible roll-up (a Channel's parent is its Space's home);
- every Scope the source **informs** also sees it;
- every Scope that **depends on** the source, and every Scope it informs, is woken;
- `relates_to` never wakes anyone; nobody is notified twice; the source never notifies itself.

This is the same shape as a work breakdown structure's status roll-up, with the sideways edges of a dependency graph added.

---

## 7. Budgeted context packing

`assemble_context` turns what the host gathered into one block of text, never longer than `Budget::max_chars` characters, in a fixed priority order:

1. own Card, parent Card, home Card (each only once);
2. the anchor chain (the message the Scope branched from and what it replied to), newest kept;
3. linked Cards: `depends_on`, then `informs`, then `relates_to`; newest first; ties by id; at most `max_linked_cards` in full, the rest named on one line;
4. recent messages, newest kept, shown oldest first.

It is a greedy fill by priority class, not an optimal knapsack: Cards above it are always worth more than anything below, so the greedy order is the right one, and it is deterministic. Cards are clipped with `...` when they do not fit; message lines and linked Cards are kept whole or left out, because half a message misleads more than a missing one.

**Boot context.** `Budget::boot()` sets `max_recents = 0`. The first turn of a session carries the Cards, but not recent messages, because the session's transcript follows. Determinism matters here: a provider's prompt cache is a prefix cache, so the same Scope state must give the same bytes, or every restart pays for the whole prompt again.

---

## Where the Model Stops Holding

- **Structure is not access.** A link or a tree line says two conversations are connected, not that a given person may see both. Hosts that skip their own check will leak.
- **One home per Space.** A Space with two "main" conversations has to pick one; roll-ups from other Channels land only there.
- **Cards go stale.** The crate checks a Card's size, not its truth. A Card that is not updated after a decision misleads every Scope that reads it.
- **Character budgets approximate tokens.** One character is not one token, and the ratio differs by script. Hosts with a tight token limit should set `max_chars` from a measured ratio for their languages.
- **Greedy packing can leave space unused.** A long linked Card that does not fit is named, not clipped, even if a shorter one after it would have fit in part.
