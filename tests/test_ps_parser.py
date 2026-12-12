"""Problem-statement structuring with a stub LLM (no API calls)."""

import json
import types

import fitz
import pytest

from synth import ps_parser


class StubLLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.prompts = reply, error, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return types.SimpleNamespace(content=self.reply)


REPLY = json.dumps({
    "problem_statement": "Build a cited QA assistant.",
    "technical_requirements": "CPU only",
    "tasks": [{"number": 1, "name": "", "description": "search", "weight": 30},
              {"number": 2, "name": "Answer", "description": "cite", "weight": 70}],
    "deliverables": ["a working demo of the assistant"],
    "evaluation_criteria": [],
    "dataset_description": "annual reports",
})


@pytest.fixture
def llm(monkeypatch):
    def install(**kw):
        stub = StubLLM(**kw)
        monkeypatch.setattr(ps_parser, "fast", stub)
        return stub
    return install


@pytest.fixture
def ps_pdf(tmp_path):
    path = tmp_path / "ps.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Problem statement: build a cited QA assistant over reports.")
    doc.save(str(path))
    doc.close()
    return path


def test_clean_text_assembled_from_sections(llm):
    llm(reply=REPLY)
    out = ps_parser.structure_ps_text("raw", source="text")
    assert "Build a cited QA assistant." in out["clean_text"]
    assert "Task 2: Answer. cite" in out["clean_text"]
    assert out["deliverables"] == ["a working demo of the assistant"]


def test_text_source_ignores_unnamed_task_weights(llm):
    llm(reply=REPLY)
    assert ps_parser.structure_ps_text("raw", source="text")["weights"] == {"Answer": 70}


def test_pdf_source_keeps_unnamed_task_weights(llm, capsys):
    llm(reply=REPLY)
    assert ps_parser.structure_ps_text("raw", source="pdf")["weights"] == {"": 30, "Answer": 70}
    assert "WEIGHTS" in capsys.readouterr().out


def test_prompt_wording_per_source(llm):
    stub = llm(reply=REPLY)
    ps_parser.structure_ps_text("abc", source="text")
    ps_parser.structure_ps_text("abc", source="pdf")
    assert "competition document" in stub.prompts[0]
    assert "competition PDF" in stub.prompts[1]


def test_unparseable_reply_falls_back_to_raw_text(llm):
    llm(reply="no json here")
    assert ps_parser.structure_ps_text("the raw ps", source="text") == {
        "clean_text": "the raw ps", "weights": {}, "deliverables": [], "tasks": []}


def test_text_source_propagates_llm_errors(llm):
    llm(error=RuntimeError("down"))
    with pytest.raises(RuntimeError):
        ps_parser.structure_ps_text("raw", source="text")


def test_pdf_is_extracted_then_structured(llm, ps_pdf):
    stub = llm(reply=REPLY)
    out = ps_parser.parse_ps_pdf(ps_pdf)
    assert "build a cited QA assistant" in stub.prompts[0]
    assert "Build a cited QA assistant." in out["clean_text"]


def test_pdf_llm_error_falls_back_to_extracted_text(llm, ps_pdf):
    llm(error=RuntimeError("down"))
    out = ps_parser.parse_ps_pdf(ps_pdf)
    assert "build a cited QA assistant" in out["clean_text"]
    assert out["weights"] == {}


def test_regex_evaluation_weights():
    w = ps_parser.extract_evaluation_weights("Product Design (25%)\nTechnical Depth: 40 marks")
    assert w.get("Product Design") == 25
    assert w.get("Technical Depth") == 40
