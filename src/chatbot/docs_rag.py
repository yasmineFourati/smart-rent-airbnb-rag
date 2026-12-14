"""RAG documentaire SmartRent — sources internes uniquement, sans source
externe. Recherche **séparée** des calculs sur le dataset.

Sources : `documentation/rapport_final`, `documentation/rapport_pedagogique`,
`app/README`, contenu documentaire de la page `app/pages/apropos.py`. Aucun
embedding. Recherche légère scikit-learn TF-IDF + cosinus sur extraits (chunks)
en mémoire, cache Streamlit `st.cache_resource`. **Aucun fichier d'index.**

Contradictions documentaires connues (audit read-only) : le chatbot ne doit pas
les amplifier ; réponses sur les sources précises + faits vérifiés (ex.
`__MANQUANT__`, `host_id`, NB09 val. vs NB11 test, test historique vs test
final indépendant).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import config

DOC_SOURCE_FILES: list[Path] = [
    config.ROOT / "documentation" / "rapport_final" / "rapport_final_smartrent.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "rapport_smartrent.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "synthese_executive.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "inventaire_notebooks.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "matrice_tracabilite.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "chronologie_projet.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "glossaire_technique.md",
    config.ROOT / "documentation" / "rapport_pedagogique" / "comparaison_experiences.csv",
    config.ROOT / "app" / "README.md",
    config.ROOT / "app" / "pages" / "apropos.py",
]

CHUNK_MAX_CHARS = 1200
CHUNK_OVERLAP = 150
DOC_K = 4


@dataclass(frozen=True)
class DocChunk:
    source: str
    section: str
    text: str


def _sliding(text: str, source: str, section: str = "") -> list[DocChunk]:
    """Fenêtre glissante sur un bloc trop long."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= CHUNK_MAX_CHARS:
        return [DocChunk(source=source, section=section, text=text)]
    out = []
    start = 0
    while start < len(text):
        piece = text[start:start + CHUNK_MAX_CHARS].strip()
        if piece:
            out.append(DocChunk(source=source, section=section, text=piece))
        if start + CHUNK_MAX_CHARS >= len(text):
            break
        start += max(1, CHUNK_MAX_CHARS - CHUNK_OVERLAP)
    return out


def _chunk_markdown(text: str, source: str) -> list[DocChunk]:
    """Découpage par titres Markdown puis taille. Provenance source + section."""
    text = text.replace("\r\n", "\n")
    sections: list[tuple[str, str]] = []
    current_title = ""
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
                current_lines = []
            current_title = line.strip().lstrip("#").strip()
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))

    if not sections:
        sections = [("", text.strip())]

    chunks: list[DocChunk] = []
    for title, body in sections:
        if not body:
            continue
        if len(body) <= CHUNK_MAX_CHARS:
            chunks.append(DocChunk(source=source, section=title, text=body))
        else:
            chunks.extend(_sliding(body, source, section=title))
    return chunks


def _chunk_plain(text: str, source: str) -> list[DocChunk]:
    return _sliding(text, source, section="")


def load_document_chunks() -> list[dict[str, str]]:
    """Charge les sources internes + découpe. Lecture seule. Fichiers absents
    ignorés explicitement (aucune invention)."""
    chunks: list[DocChunk] = []
    for path in DOC_SOURCE_FILES:
        if not path.exists():
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        source = str(path.relative_to(config.ROOT).as_posix())
        if path.suffix.lower() == ".md":
            chunks.extend(_chunk_markdown(raw, source))
        else:
            chunks.extend(_chunk_plain(raw, source))
    return [{"source": c.source, "section": c.section, "text": c.text} for c in chunks]


def retrieve_documents(
    query: str,
    k: int = DOC_K,
    chunks: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Recherche TF-IDF + cosinus. Requête vide → `[]`. Renvoie
    `source`, `section`, `extrait`, `score`, `text`. Aucune source externe."""
    if not query or not query.strip():
        return []
    corpus = chunks if chunks is not None else load_document_chunks()
    if not corpus:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception:
        return []

    texts = [c["text"] for c in corpus]
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
    )
    try:
        matrix = vectorizer.fit_transform(texts + [query])
    except ValueError:
        return []
    query_vec = matrix[-1]
    sims = (matrix[:-1] @ query_vec.T).toarray().ravel()
    order = sorted(range(len(corpus)), key=lambda i: float(sims[i]), reverse=True)

    results: list[dict[str, Any]] = []
    for i in order[:k]:
        score = float(sims[i])
        if score <= 0:
            break
        item = dict(corpus[i])
        item["score"] = round(score, 4)
        item["extrait"] = item["text"][:800]
        results.append(item)
    return results
