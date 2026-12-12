# synth — Agentic RAG for Research Synthesis

Takes a competition **problem statement** (pasted text or PDF) and produces a **multi-section literature review** in Markdown: one section per research hypothesis, each with findings, concrete recommendations, inline citations to retrieved passages, and a claim-by-claim verification result. Papers are discovered on arXiv and Semantic Scholar at run time and added to a persistent local vector store.

Built under **IITG.AI**.

| | |
|---|---|
| **Input** | Problem statement: text (≥ 100 chars after structuring) or PDF (text layer, OCR fallback for scanned pages) |
| **Output** | `synthesis-report.md`: one section per hypothesis (findings, 6–8 cited recommendations, sources, flagged claims) plus a *Gaps in Coverage* appendix |
| **Interface** | Local Streamlit app (`apps/streamlit_app.py`) |
| **LLMs** | Groq: `openai/gpt-oss-20b` (`fast`), `openai/gpt-oss-120b` (`big`) |
| **Local models** | `BAAI/bge-base-en-v1.5` embedder, `BAAI/bge-reranker-base` cross-encoder (CPU) |
| **Store** | ChromaDB + BM25 over ~1,000 papers / ~11.7k chunks, grows with every run |

---

## Pipeline

```mermaid
flowchart TD
    PS[Problem statement<br/>text or PDF] --> P1

    P1["1 · PS structuring<br/>PyMuPDF (+ Tesseract OCR) → fast LLM → clean text, task weights, deliverables"]
    P1 --> P2["2 · Orchestrator<br/>YAKE + regex keyphrases → arXiv vocabulary bootstrap →<br/>combinatorial hypotheses → arXiv title-overlap validation → big LLM polish"]
    P2 -->|5 hypotheses + search queries| P3["3 · Librarian<br/>arXiv + Semantic Scholar search → tiered critic →<br/>cross-encoder paper rerank → citation chase"]
    P3 -->|hypothesis with 0 papers| P4["4 · MCP fallback<br/>ReAct agent (big LLM) over research-tools MCP server"]
    P3 --> P5
    P4 --> P5["5 · Ingestion<br/>top 13 full-text chunked, rest abstract-only → ChromaDB, BM25 rebuilt"]
    P5 --> P6

    subgraph P6 ["6 · Synthesis loop (LangGraph, per hypothesis)"]
        R[retrieve<br/>hybrid + rerank] --> G{grade<br/>deterministic}
        G -->|sufficient or retries = 2| GEN[generate<br/>big LLM]
        G -->|insufficient / irrelevant| RF[reformulate<br/>fast LLM] --> R
        GEN --> V[verify claims<br/>big LLM, batches of 6]
    end

    P6 --> OUT[Markdown report]
```

| Stage | Module | LLM calls | Notes |
|---|---|---|---|
| 1 · PS structuring | `synth/ps_parser.py` | 1 × fast | One function, `structure_ps_text(raw, source)`; pasted text skips PDF extraction. Unparseable LLM output falls back to the raw text |
| 2 · Orchestrator | `synth/orchestrator.py` | 1 × big | Everything except the final polish is deterministic |
| 3 · Librarian | `synth/librarian.py` | fast × papers in the critic's middle band | Up to 60 candidates collected; 20 kept after rerank, plus up to 10 from the citation chase |
| 4 · MCP fallback | `synth/mcp_fallback.py`, `mcp_server/research_server.py` | big × agent steps | Runs only for hypotheses the librarian found nothing for |
| 5 · Ingestion | `synth/synthesis.py` | 0 | Full text via PyMuPDF; PDFs > 5 MB or < 500 chars of text fall back to the abstract |
| 6 · Synthesis + verification | `synth/agents.py`, `synth/synthesis.py` | per section: 1 big (generate) + 0–2 fast (reformulate) + ⌈cited claims / 6⌉ big (verify) | Grading uses reranker scores, no LLM |

---

## Components

### Orchestrator — what to research

Turns the PS into typed terms and **technique-level hypotheses**, each with a `section_type` (`sota`, `method`, `feasibility`, `dataset`) and 2–3 search queries.

| Step | Implementation |
|---|---|
| Keyphrases | Regex patterns for technical compounds + YAKE (n ≤ 3); tool names (Streamlit, GitHub, Colab, …) filtered out |
| Vocabulary bootstrap | Top keyphrases searched on arXiv; recurring title n-grams become domain vocabulary |
| Structural parse | Terms sorted into models, techniques, constraints, tasks, modalities |
| Generation | Combinatorial patterns over term pairs, only if both terms co-occur in the PS (300-char window) |
| Filtering | Jaccard dedup (> 0.5 overlap dropped) → coverage check → cap 8 per section type |
| Validation | A hypothesis is kept only if each of its source terms appears in at least one arXiv result title (kept but flagged if arXiv is unreachable). It is then tagged *established* (≥ 2 hits and ≥ 30% of the top-5 titles share ≥ 30% of the query words) or *novel*. 120 s wall-clock budget; if most checks fail, `select_top` switches to offline scoring |
| Selection | Score = hits·0.3 + keyphrase·0.2 + title match·0.5 − 0.3 per extra hypothesis of the same type; max 3 per type |
| Polish | One big-LLM call rewrites the top candidates into 5 hypothesis statements; schema-validated, malformed items backfilled from candidates |

The orchestrator uses word overlap against arXiv titles for term and hypothesis checks; embeddings are not used at this stage.

### Librarian — finding papers

| Phase | Detail |
|---|---|
| Search | Per query: 3 arXiv + 3 Semantic Scholar results, deduplicated by title |
| Tiered critic | Cosine similarity of BGE(PS) vs BGE(title + abstract): **> 0.65 keep**, **< 0.25 drop**, otherwise one fast-LLM relevance call |
| Paper rerank | Cross-encoder scores (PS, title + abstract); top 20 kept |
| Citation chase | References and citations (S2) of the top 5 papers by similarity, through the same critic, top 10 kept |

**arXiv client** (`synth/arxiv_client.py`): every arXiv search in the pipeline (orchestrator and librarian) goes through one shared `arxiv.Client` with `delay_seconds=3.0`, arXiv's requested limit of one request every 3 s. HTTP 429 / 5xx / network errors are retried after 5 s and then 10 s; other errors fail immediately. The MCP server uses the same policy with its own client.

**Semantic Scholar client** (`s2_get`): requests spaced ≥ 1.1 s; HTTP 429 / 5xx / network errors retried after 3, 6, 12 s (or `Retry-After`); only successes and definitive misses (400/404) are cached in `data/store/cache/s2/`, so transient failures are retried on the next run.

### MCP fallback

`mcp_server/research_server.py` is a standalone FastMCP server (stdio) exposing `search_arxiv`, `search_semantic_scholar` and `get_paper_citations`. For a hypothesis with no papers, `synth/mcp_fallback.py` spawns it, loads the tools into a LangGraph ReAct agent on the big model and asks for 3–5 relevant papers as JSON.

### Vector store and ingestion

| Item | Value |
|---|---|
| Embedder | `BAAI/bge-base-en-v1.5`, 768-d, normalized; queries prefixed with `Represent this sentence for searching relevant passages: ` |
| Chunking | Markdown header-aware split, ≤ 440 tokens, 60-token overlap, section path and type stored in metadata; reference sections dropped |
| Pre-built corpus | Parsed offline with `marker-pdf` (optional dependency, `store.parse_with_marker`) |
| Run-time ingestion | Top 13 papers by rerank score: PDF → PyMuPDF → chunks; others: one abstract chunk. Deduplicated by SHA-256 of the title via `data/store/manifest.json` |
| Persistence | `data/store/chroma/` (ChromaDB), `pdfs/`, `cache/s2/`; only `manifest.json` is tracked in git |

### Retrieval

```
query ─┬─ dense: ChromaDB cosine, top 20 ─┐
       └─ BM25 (rank-bm25), top 20 ───────┴─ RRF (k = 60) → k candidates
            → cross-encoder score (raw logits) → +0.5 if from a paper found for this hypothesis
            → max 3 chunks per paper → top 12 to the generator
```

`k` = 15 on the first attempt, +5 per retry. The reranker is loaded with `activation_fn=torch.nn.Identity()` so it returns raw logits; sentence-transformers ≥ 4 applies a sigmoid by default, which would put every score in 0–1 and make the grading thresholds below unreachable.

### Grading (deterministic)

Reranker scores of the retrieved chunks decide the route; no LLM call.

| Condition | Grade |
|---|---|
| top > 2.0 and mean > 0.5 | sufficient |
| top < −1.0 | irrelevant |
| top > 0.5 and > 50% of question words in chunks | sufficient |
| top > −0.5 and > 30% of question words in chunks | insufficient |
| otherwise | irrelevant |

Not sufficient → reformulate (fast LLM writes a new query) → retrieve again, at most 2 retries. After 2 retries the generator runs anyway; if the grade is still *irrelevant* it returns a fixed refusal instead of calling the LLM.

### Generation and verification

- **Generate** (big LLM): uses only the 12 passages (≤ 800 chars each) and the first 200 chars of the PS. Output is 2–3 sentences of findings plus 6–8 distinct, actionable recommendations, each citing `[n]`.
- **Verify** (`synth/synthesis.py`): the answer is split into sentences. Sentences with citations are checked in batches of 6, each claim only against the passages it cites (≤ 500 chars each). Uncited sentences of ≥ 80 chars that aren't gap notes are flagged automatically. A section counts as *verified* only if no claim is flagged. Verifier errors are recorded as "not checked", not as failures.

---

## Retrieval evaluation

| Configuration | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|
| Dense only | 0.65 | 0.58 | 0.61 |
| BM25 only | 0.58 | 0.52 | 0.55 |
| Hybrid (no rerank) | 0.78 | 0.71 | 0.74 |
| Hybrid + rerank | 0.89 | 0.82 | 0.85 |
| **Full pipeline** | **0.91** | **0.85** | **0.88** |

> These figures come from an earlier evaluation run. The query set and evaluation script are not yet in this repository, and the numbers have not been re-measured since the reranker and LLM changes. A reproducible MRR / Hit@5 evaluation is planned to replace this table.

---

## Measured run

One end-to-end run through the Streamlit app on 12 Dec 2026, made before the shared arXiv client was added: CPU only (no GPU), Groq free tier, Semantic Scholar key set. Input was a 567-character problem statement for a CPU-only question-answering assistant over financial filings, with weighted evaluation criteria.

| Stage | Result | Time (approx.) |
|---|---|---|
| Model load + 1 · PS structuring | 1,723-char structured PS; 3 evaluation weights (40 / 30 / 30) extracted | ~2.5 min combined with stage 2 |
| 2 · Orchestrator | 68 raw → 31 deduplicated → 36 after coverage → 22 capped → 5 hypotheses (3 `method`, 2 `feasibility`). 17 of 22 arXiv checks failed with HTTP 429, so offline scoring was used | |
| 3 · Librarian | 30 papers kept | ~5.5 min |
| 4 · MCP fallback | Ran for 1 hypothesis with no papers | < 1 min |
| 5 · Ingestion | 29 new papers: 11 full-text PDFs, 18 abstract-only; +362 chunks (11,327 → 11,689) | ~3.5 min |
| 6 · Synthesis + verification | 5 sections, 25 distinct sources cited, 2 / 5 sections fully verified, 7 claims flagged for review | ~6 min |
| **Total** | | **~18 min** |

| External service | Behaviour during the run |
|---|---|
| arXiv | Almost every request in stages 2–3 returned HTTP 429 (33 logged); paper results came mainly from Semantic Scholar |
| Semantic Scholar | Frequent HTTP 429s, recovered by the 3 / 6 / 12 s retries; 1 search failed after all retries and was not cached |
| Groq | No errors; structuring, hypothesis polish and claim verification all returned parseable JSON |

Flagged claims were recommendations whose specific detail (a benchmark result, a threshold, a quantization factor) was not in the cited passage, while the general point was supported.

---

## Running locally

Requirements: Python 3.11, a [Groq API key](https://console.groq.com/keys) (free tier works). Optional: a [Semantic Scholar API key](https://www.semanticscholar.org/product/api) and the Tesseract binary (only for scanned PDFs).

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt  # CPU-only PyTorch via the extra index in the file
cp .env.example .env             # then fill in GROQ_API_KEY
streamlit run apps/streamlit_app.py
```

The first start downloads the two BGE models (~1.5 GB). The app runs the six stages with live status and offers the report as a download.

### Configuration

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | yes | Both LLMs |
| `S2_API_KEY` | no | Semantic Scholar key; without it requests use the shared, much lower unauthenticated limit |
| `DATA_DIR` | no | Store location (default `data/store/`) |

Free-tier Groq limits for both models: 1,000 requests/day and 8,000 tokens/minute. A synthesis section sends roughly 6–7k tokens, so the big model is the bottleneck; LangChain retries automatically when the per-minute limit is hit.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest                  # fast suite, fake models, no network (~5 s)
pytest --real-models    # also runs tests that load the real BGE models
ruff check .
```

| Suite | Covers |
|---|---|
| `test_pipeline_e2e.py` | All six stages end to end with LLMs, arXiv, Semantic Scholar, PDF downloads and the MCP subprocess faked; checks each section has an answer, citations and a retrieve → grade → generate → verify trace |
| `test_orchestrator.py` | Term cleaning, tool filter, scoring, compatibility, dedup, caps, LLM-output validation |
| `test_ps_parser.py` | PDF and text structuring paths, fallbacks, error handling |
| `test_retrieval_and_synthesis.py` | Chunking, grading thresholds, claim extraction, report cleanup |
| `test_s2_client.py` | Semantic Scholar pacing, retries, `Retry-After`, what is and isn't cached |
| `test_arxiv_client.py` | Shared arXiv client: 3 s pacing, which errors are retried, orchestrator and librarian both use it, failures not cached |
| `test_real_models.py` (slow) | Reranker returns raw logits, chunks fit the real tokenizer, embedding sanity |

`tests/fakes.py` replaces the embedder, reranker and tokenizer with word-overlap fakes. CI (GitHub Actions) runs ruff and the fast suite on every push to `main` and on pull requests.

---

## Repository layout

```
synth/                  pipeline package
  config.py             Groq clients, S2 settings, JSON repair helper
  ps_parser.py          PS extraction (PyMuPDF, OCR) and LLM structuring
  orchestrator.py       hypothesis generation
  arxiv_client.py       shared, 3 s-paced arXiv client
  librarian.py          paper search, critic, rerank, citation chase, S2 client
  store.py              ChromaDB, embedder, chunking, manifest
  retrieval.py          BM25, hybrid retrieval, cross-encoder
  agents.py             LangGraph nodes and graphs
  synthesis.py          ingestion, claim verification, report assembly
  mcp_fallback.py       ReAct agent over the MCP server
apps/streamlit_app.py   UI
mcp_server/             standalone FastMCP research-tools server
data/store/             vector store (only manifest.json tracked)
tests/                  pytest suite
```

## Known limitations

- **arXiv pacing vs. validation budget.** With requests 3 s apart, the orchestrator's 120 s validation budget covers about 40 arXiv requests; hypotheses not checked within it are kept and marked unvalidated. Repeat queries are served from an in-process cache.
- **Model change.** Prompts were developed on Llama 3.1 8B / 3.3 70B, which Groq has retired. They run on gpt-oss-20b / 120b without code changes, but output style has not been re-tuned.
- **Shared store.** Every run writes new papers into the same store, so results depend on what earlier runs ingested.
