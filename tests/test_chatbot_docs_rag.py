"""RAG documentaire interne + fallback + verbatim vérifiés."""

from __future__ import annotations

from src.chatbot import docs_rag


def test_doc_sources_exist_and_no_external():
    present = [p for p in docs_rag.DOC_SOURCE_FILES if p.exists()]
    assert present, "aucune source doc interne trouvée"
    sources = [str(p) for p in docs_rag.DOC_SOURCE_FILES]
    assert any("rapport_final_smartrent.md" in s for s in sources)
    assert any("rapport_smartrent.md" in s for s in sources)
    assert any("app" in s and "README.md" in s for s in sources)
    assert any("apropos.py" in s for s in sources)
    assert not any(s.startswith(("http://", "https://")) for s in sources)
    for s in sources:
        assert "host_about" not in s.lower()


def test_load_chunks_and_sources():
    chunks = docs_rag.load_document_chunks()
    assert chunks, "chunks vides"
    assert len(chunks) > 10
    for c in chunks[:20]:
        assert c["source"].startswith(("documentation", "app"))
        assert c["text"].strip()
    sources = {c["source"] for c in chunks}
    assert any("rapport_final_smartrent.md" in s for s in sources)
    assert any("app/README.md" in s for s in sources)


def test_retrieve_documents_hit_and_provenance():
    chunks = docs_rag.load_document_chunks()
    results = docs_rag.retrieve_documents("Quel est le modèle retenu Early Fusion D200 HGB ?", k=4, chunks=chunks)
    assert results
    for r in results:
        assert r["source"]
        assert "extrait" in r or "text" in r
        assert r["score"] > 0
    top = results[0]
    assert "D200" in top["text"] or "D200" in top["extrait"] or "HGB" in top["text"] or "Early Fusion" in top["text"]


def test_retrieve_documents_empty_query():
    assert docs_rag.retrieve_documents("") == []
    assert docs_rag.retrieve_documents("   ") == []


def test_retrieve_documents_empty_corpus():
    assert docs_rag.retrieve_documents("test", chunks=[]) == []


def test_retrieve_documents_no_match_returns_empty():
    chunks = [{"source": "x.md", "section": "", "text": "apple banana cherry"}]
    assert docs_rag.retrieve_documents("quantum cryptography physics", chunks=chunks) == []


def test_chunking_source_and_section():
    md = "# Titre\n\n## Section A\n\nContenu A.\n\n## Section B\n\nContenu B.\n"
    chunks = docs_rag._chunk_markdown(md, "test.md")
    sections = {c.section for c in chunks}
    assert "Section A" in sections and "Section B" in sections
    assert all(c.source == "test.md" for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_long_paragraph_split_with_overlap():
    long = "mot " * 1000
    chunks = docs_rag._sliding(long, "x", section="s")
    assert len(chunks) > 1
    assert all(len(c.text) <= docs_rag.CHUNK_MAX_CHARS for c in chunks)


def test_verified_project_content_available():
    """Contradictions connues documentées + faits clés présents."""
    chunks = docs_rag.load_document_chunks()
    blob = "\n".join(c["text"] for c in chunks)
    for needle in ("D200__HGB", "74", "200", "274", "110,55"):
        assert needle in blob or needle in blob.replace("110.55","110,55"), needle
