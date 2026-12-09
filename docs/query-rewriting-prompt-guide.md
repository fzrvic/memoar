# Query Rewriting & Structured Prompting Guide

A practical reference for **standalone query rewriting** in Conversational RAG and **writing deterministic, rule-heavy prompts** for local LLMs (such as `phi4-mini`).

---

## 1. Why Query Rewriting Matters

In multi-turn RAG, follow-up questions often rely on pronouns or ellipsis:

- **Turn 1**: *"What are the three server states in Raft consensus?"*
- **Turn 2**: *"How does it handle timeouts?"*

If you send *"How does it handle timeouts?"* directly to a retriever, `"it"` has no semantic signal—so a corpus with multiple timeout docs (e.g., `api-error-codes.md` vs. `distributed-systems-lecture.md`) will pull irrelevant chunks.

**Standalone query rewriting** (`rewrite_standalone_query()` in [`src/memoar/core/conversation.py`](../src/memoar/core/conversation.py)) resolves those references *before* retrieval:

> *"How does Raft consensus handle timeouts in Leader, Follower, and Candidate states?"*

### Key Design Patterns
- **Skip Turn 1**: When conversation history is empty, skip the rewriter LLM call to save latency.
- **Keep `temperature=0.0`**: Rewriting is a deterministic transformation, not creative generation.
- **Pair with Output Cleanup & Fallback**: Small local models may still emit prefixes (`Standalone query:`) or quotes. Always strip them (`_clean_rewritten_query()`) and fall back to the raw question if the LLM is unreachable or returns empty text.
- **Separate Retrieval Query from Generation Question**: Use the rewritten query for `retrieve()`, but keep the user's original question + `Recent Conversation:` in `build_grounded_prompt()` so the answer feels natural.

---

## 2. Writing Detailed Prompts with Complex Logic

When a prompt must enforce multiple rules, negative constraints, or strict formatting:

1. **Separate Role, Rules, Inputs, and Output Cue**:
   Use explicit section headers (`Rules:`, `Context Excerpts:`, `Recent Conversation:`, `Question:`, `Answer:`) so the model clearly distinguishes instructions from data.
2. **State Negative Constraints Explicitly**:
   Tell the model what *not* to do (e.g., *"Do NOT answer the question"*, *"never use Recent Conversation as a factual source"*).
3. **Provide Exact Fallback Strings**:
   When grounding is required, specify the exact refusal phrase (e.g., `"I don't have enough information in the indexed notes to answer that."`).
4. **Constrain Output Shape**:
   Ask for a single line, no quotes, and no preamble—and still validate/clean the output in code.
5. **Bound Context Budgets**:
   Use a dual-bounded sliding window (`max_turns=6`, `max_chars=4000`) so conversation history never crowds out retrieved `Context Excerpts`.

---

## 3. Recommended References

### Research & Patterns
- **Rewrite-Retrieve-Read** (Ma et al., 2023) — Rewriting raw queries into search-optimized queries before retrieval.
- **HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels** (Gao et al., 2022) — Generating hypothetical documents to bridge query-document vocabulary gaps.
- **Anthropic Contextual Retrieval & Prompt Engineering Docs** — Structuring prompts with clear delimiters, negative constraints, and deterministic outputs.
- **LlamaIndex / LangChain Query Transformations** — Condense-question, multi-query expansion, and step-back prompting patterns.

### Books
- ***Prompt Engineering for LLMs*** — John Berryman & Albert Ziegler (O'Reilly): Structuring complex prompts, context budgets, few-shot examples, and edge-case handling.
- ***AI Engineering*** — Chip Huyen (O'Reilly): Designing prompts as part of production RAG systems, evaluation, and guardrails.
