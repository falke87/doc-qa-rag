"""Unit tests that run without network access or API keys:  pytest -q"""

from langchain_core.documents import Document

from rag_core import (build_prompt, calc_cost, chunk_id, estimate_tokens,
                      format_source, load_documents, split_documents)


def test_load_documents_reads_md_and_txt(tmp_path):
    (tmp_path / "a.md").write_text("# Titel\nInhalt A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Inhalt B", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("x,y", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert [d.metadata["source"] for d in docs] == ["a.md", "b.txt"]


def test_split_keeps_metadata_and_overlaps():
    doc = Document(page_content="Satz. " * 400, metadata={"source": "x.md", "page": None})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "x.md" for c in chunks)
    assert all(len(c.page_content) <= 200 for c in chunks)


def test_chunk_id_is_stable():
    doc = Document(page_content="abc", metadata={"source": "x.md", "page": 1})
    assert chunk_id(doc) == chunk_id(Document(page_content="abc", metadata={"source": "x.md", "page": 1}))


def test_build_prompt_numbers_sources():
    docs = [Document(page_content="A", metadata={"source": "a.pdf", "page": 3}),
            Document(page_content="B", metadata={"source": "b.md", "page": None})]
    prompt = build_prompt("Frage?", docs)
    assert "[1] (a.pdf, S. 3)" in prompt
    assert "[2] (b.md)" in prompt
    assert prompt.endswith("Question: Frage?")


def test_format_source_without_page():
    assert format_source(Document(page_content="x", metadata={"source": "b.md", "page": None})) == "b.md"


def test_calc_cost():
    assert calc_cost(1_000_000, 500_000, 1.0, 4.0) == 3.0


def test_calc_cost_is_none_without_prices():
    assert calc_cost(100, 100, None, 4.0) is None


def test_estimate_tokens():
    assert estimate_tokens("a" * 400) == 100


# --- answer_question with a fake vector store and a fake Anthropic client ---

import sys
import types

from rag_core import Settings, answer_question


class FakeStore:
    def similarity_search_with_score(self, question, k):
        doc = Document(page_content="Hotel: max. 190 Euro in Paris.",
                       metadata={"source": "reise.md", "page": None})
        return [(doc, 0.1)]


def test_answer_question_uses_llm_and_reports_tokens(monkeypatch):
    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            block = types.SimpleNamespace(type="text", text="190 Euro pro Nacht [1].")
            usage = types.SimpleNamespace(input_tokens=120, output_tokens=10)
            return types.SimpleNamespace(content=[block], usage=usage)

    fake_module = types.SimpleNamespace(Anthropic=lambda: types.SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)

    settings = Settings()
    settings.price_in, settings.price_out = 1.0, 5.0
    answer = answer_question("Hotel Paris?", settings, store=FakeStore())

    assert answer.text == "190 Euro pro Nacht [1]."
    assert answer.sources == ["reise.md"]
    assert (answer.tokens_in, answer.tokens_out) == (120, 10)
    assert abs(answer.cost_usd - (120 * 1.0 + 10 * 5.0) / 1_000_000) < 1e-12
    assert "[1] (reise.md)" in captured["messages"][0]["content"]


def test_answer_question_dry_run_makes_no_llm_call(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import would fail
    answer = answer_question("Hotel Paris?", Settings(), store=FakeStore(), dry_run=True)
    assert answer.estimated and answer.tokens_out == 0
