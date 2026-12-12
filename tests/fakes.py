"""Lightweight stand-ins for the BGE models and the Groq LLMs.

They let the whole pipeline run in tests without downloading ~1.5 GB of
models, calling an API, or touching the network. They keep the interfaces
synth uses (encode / predict / tokenizer encode+decode / invoke) and give
roughly sensible behaviour: word overlap drives similarity and relevance.
"""

import json
import re
import types
import zlib

import numpy as np

DIM = 768
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "in", "for", "and", "or", "to", "with", "by", "on",
         "is", "are", "this", "that", "represent", "sentence", "searching",
         "relevant", "passages"}


def words(text):
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class FakeEmbedder:
    """Hashed bag-of-words vectors: cosine similarity tracks word overlap."""

    def __init__(self, *args, **kwargs):
        pass

    def _one(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for w in words(text):
            v[zlib.crc32(w.encode()) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, **kwargs):
        if isinstance(texts, str):
            return self._one(texts)
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)


class FakeCrossEncoder:
    """Relevance as query-word overlap, on a logit-like scale (about -4 to +6)."""

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, pairs, **kwargs):
        out = []
        for query, passage in pairs:
            q, p = set(words(query)), set(words(passage))
            overlap = len(q & p) / len(q) if q else 0.0
            out.append(10.0 * overlap - 4.0)
        return np.array(out, dtype=np.float32)


class FakeTokenizer:
    """Whitespace tokenizer with a growing vocabulary."""

    def __init__(self):
        self.vocab, self.inv = {}, {}

    def encode(self, text, add_special_tokens=True):
        ids = []
        for tok in text.split():
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
                self.inv[self.vocab[tok]] = tok
            ids.append(self.vocab[tok])
        return ids

    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids)


class FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        return FakeTokenizer()


def install_fake_models():
    """Swap the model classes before synth.store / synth.retrieval import them."""
    import sentence_transformers
    import transformers

    sentence_transformers.SentenceTransformer = FakeEmbedder
    sentence_transformers.CrossEncoder = FakeCrossEncoder
    transformers.AutoTokenizer = FakeAutoTokenizer


class FakeLLM:
    """Routes each prompt to a canned reply based on which pipeline step sent it."""

    def __init__(self):
        self.calls = []

    def invoke(self, prompt):
        step, reply = self._route(prompt)
        self.calls.append(step)
        return types.SimpleNamespace(content=reply)

    def _route(self, prompt):
        if "extracting a structured problem statement" in prompt:
            return "structure_ps", json.dumps({
                "problem_statement": PS_TEXT,
                "tasks": [{"number": 1, "name": "Hybrid retrieval", "description": "search", "weight": 60},
                          {"number": 2, "name": "Cited answers", "description": "generate", "weight": 40}],
                "deliverables": ["a working question answering demo"],
                "evaluation_criteria": [],
            })
        if "research strategist" in prompt:
            return "hypotheses", json.dumps({"hypotheses": [
                {"hypothesis": "Hybrid dense and sparse retrieval improves recall for financial question answering",
                 "search_queries": ["hybrid dense sparse retrieval", "financial question answering retrieval"],
                 "section_type": "method"},
                {"hypothesis": "Cross-encoder reranking raises precision of retrieved evidence",
                 "search_queries": ["cross encoder reranking", "passage reranking precision"],
                 "section_type": "sota"},
            ]})
        if "Is this paper relevant" in prompt:
            return "critic", '{"relevant": true, "reason": "on topic"}'
        if "writing a section of a research literature review" in prompt:
            return "generate", ("FINDINGS: Hybrid retrieval combines lexical and dense signals [1]. "
                                "RECOMMENDATIONS: Use reciprocal rank fusion to merge BM25 and dense results [1][2]. "
                                "Rerank the fused candidates with a cross-encoder before generation [2]. "
                                "The passages do not cover latency on mobile hardware.")
        if "fact-checking a literature review" in prompt:
            n = len(re.findall(r"^CLAIM \d+:", prompt, re.M))
            return "verify", json.dumps({"verdicts": [
                {"claim": i + 1, "supported": True, "reason": "matches passage"} for i in range(n)]})
        if "The search failed" in prompt:
            return "reformulate", '{"query": "retrieval augmented generation evidence"}'
        return "other", "{}"


PS_TEXT = ("Build a lightweight question answering assistant over financial reports. "
           "It must retrieve evidence with hybrid dense and sparse retrieval, rerank passages "
           "with a cross encoder, and generate answers with citations while running on limited compute.")


def fake_paper(query, i):
    """A paper dict shaped like librarian.arxiv_search output, with no PDF (abstract-only ingestion)."""
    return {
        "title": f"{query.title()} Study {i}",
        "abstract": (f"We study {query} for question answering over financial reports. "
                     "Hybrid dense and sparse retrieval with cross encoder reranking improves evidence "
                     "quality and citation accuracy under limited compute."),
        "year": 2024, "pdf_url": None, "arxiv_id": None, "source": "arxiv",
    }


class FakeArxivResult:
    def __init__(self, title):
        self.title = title
