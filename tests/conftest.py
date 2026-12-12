"""Shared pytest setup.

By default the BGE models are replaced with fakes (tests/fakes.py), so the
suite needs no model downloads, API keys or network — this is what CI runs.
`pytest --real-models` loads the real models and also runs tests marked
`slow`.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make tests/fakes.py importable


def pytest_addoption(parser):
    parser.addoption("--real-models", action="store_true", default=False,
                     help="load the real BGE embedder/reranker and run tests marked slow")


def pytest_configure(config):
    # Must run before any synth module is imported: synth.store reads DATA_DIR
    # and loads the models at import time.
    os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="synth-test-store-")
    os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
    if not config.getoption("--real-models"):
        from fakes import install_fake_models
        install_fake_models()


def pytest_collection_modifyitems(config, items):
    if config.getoption("--real-models"):
        return
    skip = pytest.mark.skip(reason="needs real models: run with --real-models")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def state():
    """Factory for a fresh RAGState dict."""
    def make(**kw):
        base = {"question": "", "sub_queries": [], "source_papers": [], "ps_context": "",
                "route": "rag", "chunks": [], "grade": "sufficient", "retries": 0,
                "reformulated": [], "answer": "", "citations": [], "verified": False, "trace": []}
        base.update(kw)
        return base
    return make
