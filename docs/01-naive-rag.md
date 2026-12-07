# 01 — Naive (Basic) RAG Architecture

## 1. Overview

**Goal:** Build the *Personal Notes & Runbook Q&A Bot* from [`RAG_Learning_Roadmap.md`](../RAG_Learning_Roadmap.md) using a minimal, framework-free local stack with zero external API keys.

**Roadmap Concepts Covered:**
- Document loading with source provenance (`*.md`)
- Fixed-size overlapping character chunking (`chunk_size=400`, `overlap=80`)
- Local dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384 dims)
- Vector similarity search (NumPy cosine similarity)
- Grounded prompt injection with inline `[source.md]` citations and refusal rules (`phi4-mini` via Ollama)

---

## 2. Architecture Diagram

```mermaid
flowchart LR
    subgraph Offline["Offline Indexing (memoar ingest)"]
        D["data/*.md"] --> L["load_markdown_files()"]
        L --> C["fixed_size_chunk(size=400, overlap=80)"]
        C --> E["LocalEmbedder.embed_texts()"]
        E --> J["index/chunks.json"]
        E --> V["index/embeddings.npy"]
    end

    subgraph Online["Online Query (memoar query --strategy naive)"]
        Q["User Question"] --> QE["LocalEmbedder.embed_query()"]
        QE --> S["cosine_similarity() vs embeddings.npy"]
        V --> S
        J --> K["Top-k Chunks (default k=3)"]
        S --> K
        K --> P["build_grounded_prompt()"]
        P --> O["call_ollama() (phi4-mini)"]
        O --> A["Grounded Answer + [source.md] Citations"]
    end
```

---

## 3. Components

| Module | Responsibility | Key Symbols |
| --- | --- | --- |
| [`src/memoar/chunking.py`](../src/memoar/chunking.py) | Load `*.md` files and slice fixed-size overlapping windows | `Chunk`, [`load_markdown_files()`](../src/memoar/chunking.py#L36-L48), [`fixed_size_chunk()`](../src/memoar/chunking.py#L51-L93) |
| [`src/memoar/embeddings.py`](../src/memoar/embeddings.py) | Encode text into 384-D vectors and compute cosine similarity | `DEFAULT_MODEL`, [`LocalEmbedder`](../src/memoar/embeddings.py#L10-L40), [`cosine_similarity()`](../src/memoar/embeddings.py#L43-L51) |
| [`src/memoar/store.py`](../src/memoar/store.py) | Persist and load index artifacts + resolve `data/` and `index/` paths | `IndexData`, [`save_index()`](../src/memoar/store.py#L31-L53), [`load_index()`](../src/memoar/store.py#L56-L73) |
| [`src/memoar/ingest.py`](../src/memoar/ingest.py) | Orchestrate loading, chunking, embedding, and saving | `IngestResult`, [`run_ingest()`](../src/memoar/ingest.py#L28-L74) |
| [`src/memoar/query.py`](../src/memoar/query.py) | Top-$k$ cosine retrieval, grounded prompt formatting, and Ollama HTTP client | [`retrieve_top_k()`](../src/memoar/query.py#L42-L54), [`build_grounded_prompt()`](../src/memoar/query.py#L57-L79), [`call_ollama()`](../src/memoar/query.py#L82-L118), [`QueryService`](../src/memoar/query.py#L121-L246) |
| [`src/memoar/compare.py`](../src/memoar/compare.py) | Compare TF-IDF vs. dense embeddings and inspect chunk boundaries | [`check_chunk_boundaries()`](../src/memoar/compare.py#L62-L85), [`run_comparison()`](../src/memoar/compare.py#L88-L132) |
| [`src/memoar/cli.py`](../src/memoar/cli.py) | Thin `argparse` dispatcher for `ingest`, `query`, `compare_tfidf`, and `eval` | [`build_parser()`](../src/memoar/cli.py#L123-L349), [`main()`](../src/memoar/cli.py#L352-L360) |

---

## 4. Data Model & Index Storage

Each slice is represented by the [`Chunk`](../src/memoar/chunking.py#L11-L18) dataclass:
- `chunk_id`: `"{source}::chunk_{idx}"` (e.g., `nginx-runbook.md::chunk_0`)
- `source`: source Markdown filename (used for citations and evaluation)
- `text`: sliced substring `text[start_char:end_char]`
- `start_char` / `end_char`: exact character offsets in the source document

[`save_index()`](../src/memoar/store.py#L31-L53) writes two row-aligned files into `index/`:
- `index/chunks.json`: JSON object containing `"model"`, `"chunk_size"`, `"overlap"`, and `"chunks"` (list of serialized `Chunk` dicts).
- `index/embeddings.npy`: NumPy `float32` array of shape `(N, 384)` where row `i` corresponds to `chunks[i]`.

---

## 5. Retrieval & Generation Details

- **Cosine Similarity ([`cosine_similarity()`](../src/memoar/embeddings.py#L43-L51)):**
  $$\text{similarity}(q, M_i) = \frac{M_i \cdot q}{\max(\|q\| \, \|M_i\|, 10^{-12})}$$
  Ranks all $N$ chunks with `np.argsort(scores)[::-1][:k]`.

- **Grounded Prompt ([`build_grounded_prompt()`](../src/memoar/query.py#L57-L79)):**
  - Formats each retrieved chunk as `Source: [filename.md] (chars start-end)`.
  - Instructs the model to:
    1. Answer **only** from the retrieved excerpts (reading overlapping adjacent excerpts carefully).
    2. Cite every factual claim inline with `[filename.md]`.
    3. Reply with `"I don't have enough information in the indexed notes to answer that."` when evidence is absent.

- **Local Ollama Generation ([`call_ollama()`](../src/memoar/query.py#L82-L118)):**
  - Sends HTTP `POST` to `http://localhost:11434/api/generate` (`OLLAMA_URL`) using `phi4-mini` (`OLLAMA_MODEL`), `"options": {"temperature": 0.0}`, `timeout=120`, and optional `json_mode=True` (`"format": "json"` for LLM-as-a-judge in `eval`).
  - `--llm auto` (default) uses Ollama if reachable and prints HTTP errors (such as missing models) while falling back cleanly to retrieval-only when Ollama is offline; `--llm ollama` forces an error if unreachable; `--llm none` skips generation.

---

## 6. Design Decisions & Trade-Offs

- **Framework-free Python + NumPy:** Keeps chunking, similarity math, and prompt construction transparent without LangChain/LlamaIndex abstractions or an external vector DB server.
- **Lazy `SentenceTransformer` import:** [`LocalEmbedder.__init__`](../src/memoar/embeddings.py#L13-L18) imports `sentence_transformers` inside `__init__` so `uv run memoar --help` avoids PyTorch startup latency.
- **Model pinned inside index metadata:** `chunks.json` records `"model"` so [`QueryService.from_index_dir()`](../src/memoar/query.py#L148-L162) always loads the same embedding model used at ingest time.
- **400-character chunks vs. 256-token limit:** `all-MiniLM-L6-v2` truncates inputs beyond 256 WordPiece tokens (~800–1,000 chars); `chunk_size=400` (~80–100 tokens) keeps every chunk well inside the embedding window, at the cost of splitting longer sections.

---

## 7. Known Limitations (Key Takeaways)

Running `uv run memoar compare_tfidf` on the 4 initial runbooks ([`nginx-runbook.md`](../data/nginx-runbook.md), [`postgres-backup.md`](../data/postgres-backup.md), [`incident-response.md`](../data/incident-response.md), [`dev-setup-notes.md`](../data/dev-setup-notes.md)) demonstrates both failure modes highlighted in the roadmap:

1. **Why Pure Keyword / TF-IDF Matching Fails:**
   - *Vocabulary mismatch:* On *"What should I do if the database runs out of client slots?"*, TF-IDF ranked `nginx-runbook.md::chunk_1` (`0.1462`) #1, while dense embeddings ranked `postgres-backup.md::chunk_3` (`max_connections`, `0.4047`) #1. On *"How fast do we need to write up an outage report?"*, TF-IDF ranked `postgres-backup.md::chunk_2` (`0.1505`) #1, while dense embeddings retrieved `incident-response.md::chunk_2`/`chunk_3` (`0.3918` / `0.3884`).
   - *Stop-word dilution & length penalty:* Even on *"What is the exact pg_basebackup command?"*, un-tuned TF-IDF ranked `nginx-runbook.md::chunk_3` (`0.1453`, matching `"is"` and `"the"`) above `postgres-backup.md::chunk_1`, whereas dense embeddings ranked `postgres-backup.md::chunk_1` (`0.5336`) #1.

2. **Why Fixed-Character Chunking Fails:**
   - [`check_chunk_boundaries()`](../src/memoar/compare.py#L62-L85) flagged **14 / 16 chunks** (`size=400, overlap=80`) with mid-sentence cuts, split fenced code blocks (odd ```` ``` ```` count), or split Markdown table boundaries.
   - Splitting `nginx-runbook.md` at char 400 severed `nginx -s reload` from its explanation (`serving active HTTP reques`), which caused a smaller 3B model (`llama3.2`) to conflate `chunk_1`'s `systemctl restart nginx` with a zero-downtime reload before switching to `phi4-mini` and refining the prompt.
   - At `--chunk-size 150 --overlap 0`, `postgres-backup.md` decapitated its Markdown table—separating column headers (`| Instance RAM | Recommended max_connections | shared_buffers |`) from the numeric rows (`| 64 GB | 500 | 16 GB |`).

---

## 8. Benchmark Baseline (`galileo-ai/ragbench` — `techqa / test`)

*15 questions (12 answerable, 3 unanswerable), 75 unique technotes → 1,006 chunks (`size=400, overlap=80, top_k=3`), `all-MiniLM-L6-v2` + `phi4-mini` (see [Evaluation Metrics Guide](evaluation-metrics.md)).*

| Doc Recall@3 | MRR@3 | Evidence Recall@3 | Faithfulness | Answer Relevance | Citation Rate | Neg. Rejection | CRAG (`+1/0/-1`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50.0% | 0.4583 | 16.3% | 100.0% | 33.3% | 50.0% | 100.0% | +0.133 |

---

## 9. How to Run

```bash
uv run memoar ingest
uv run memoar query "How do I bounce nginx without dropping traffic?" --strategy naive --show-prompt
uv run memoar compare_tfidf
uv run memoar eval --retrieval-only --strategy naive
```
