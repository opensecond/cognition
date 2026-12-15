# ADR-0001: Architecture of `opensecond-scope`

- **Status:** Accepted
- **Date:** 2026-12-15
- **Context:** Designing the eighth pillar of the `cognition` workspace (`crates/opensecond-scope`): a conversation tree for an assistant that works in many conversations, across more than one Space, with zero hidden I/O. It generalizes a tree that had one forced root conversation and one set of hard-coded ids.

---

## Decisions

### 1. Rooted at Spaces, with an optional home Channel
A single forced root cannot hold a second Space, and it makes every conversation a descendant of one place. The tree's roots are Spaces. Each Space may name one ongoing Scope as its **home**, which acts as the parent of the Space's other Channels for upward walks only (ancestors, roll-ups, read rules). A host that had one root keeps its behavior by making that root the home of its only Space; a team Space can simply have no home.

### 2. Lifetime, not depth, decides shape
`Lifetime::Ongoing` Scopes (Channels) sit directly under their Space and never nest. `Lifetime::Bounded` Scopes (`Thread`, `Task`) always have a parent Scope in the same Space. The gates refuse a nested Channel (`OngoingMustSitUnderSpace`), a bounded Scope with no parent (`BoundedNeedsParentScope`), and a parent in another Space (`CrossSpaceParent`).

### 3. Generic over the host's ids
`ScopeTree<Sp, Sc, M = u64>` takes any `Ord + Clone` Space and Scope ids and any anchor id; `CardEntry<Sc, T>` takes any `Ord` timestamp. Links are read through the `LinkEdge<Sc>` trait, so a host's stored rows are checked in place, without copying them into the crate's types.

### 4. Lenient building, strict gates
`ScopeTree::with_homes` never fails. Stored data may hold dangling parents, self parents or cycles, and every walk stops on them safely. Invalid homes are ignored. Only the `validate_*` methods refuse things, and they apply to new changes.

### 5. Structural reads only
`may_read` and `readable_nodes` answer whether two Scopes are connected by the tree or a link. Whether a person or agent may see a Scope is the host's access check, applied before context is packed.

### 6. Labels are the host's
`assemble_context_with` takes the section headings as `ContextLabels`, so a host that adopts the crate keeps its prompt text byte for byte (and its prompt cache). `assemble_context` uses the crate's own wording.

### 7. No adapters in the crate
Unlike its siblings, the crate has no `sqlite` or `mcp` feature. The tree is a view over rows the host already stores (its conversations and links), so a second store would only drift from the first.

---

## Accepted Trade-Offs
- **One home per Space.** The first valid home named for a Space wins. Spaces that want two hubs model the second as an ordinary Channel with `informs` links.
- **Characters, not tokens.** Budgets count Unicode scalar values. It is exact, deterministic and free of a tokenizer dependency, at the cost of being an approximation of the model's real limit.
- **Greedy packing by priority class.** Simpler and deterministic. It can leave a few characters unused where a knapsack would have clipped a lower-priority Card in.
- **Old nested Channels are walked, not repaired.** A host with stored Channels under Channels still gets correct walks; the gates only stop new ones.
