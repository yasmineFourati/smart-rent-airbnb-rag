"""Prétraitement textuel — reproductibilité stricte des Notebooks 02 et 05.

Deux fonctions, dans l'ordre exact des notebooks :

1. ``clean_text`` (Notebook 02, cellule 162) : brut → ``description_clean``.
2. ``nlp_clean_v2`` (Notebook 05, cellule 40) : ``description_clean`` →
   ``description_nlp``, colonne sur laquelle le TF-IDF a été ajusté.

Validé par ``tests/test_text.py`` : l'application de ces deux fonctions à
l'ensemble des 40 326 descriptions du jeu de données reproduit la colonne
``description_nlp`` stockée **sans aucune différence**.
"""

from __future__ import annotations

import re
from html import unescape

# --- Notebook 02 : nettoyage structurel -------------------------------------

_TAG_RE = re.compile(r"<[^>]*>")
_SPACES_RE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    """Nettoyage conservateur du HTML et des espaces (Notebook 02)."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""

    text = unescape(str(value))          # entités HTML
    text = _TAG_RE.sub(" ", text)        # balises HTML -> espace
    text = _SPACES_RE.sub(" ", text).strip()
    return text


# --- Notebook 05 : nettoyage NLP v2 -----------------------------------------

_LEGAL_PATTERNS = [
    re.compile(r"For more legal information,\s*visit our Help Center\b", re.IGNORECASE),
    re.compile(r"For more information,\s*visit our Help Center\b", re.IGNORECASE),
]

_REGISTRATION_RE = re.compile(r"Registration Details", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^\s*\d{12,13}\s*$")
_EXEMPT_RE = re.compile(r"^\s*Exempt\s*-\s*hotel-type listing\.?\s*$", re.IGNORECASE)
_MOBILITY_RE = re.compile(
    r"^\s*:?\s*available with a mobility lease only"
    r'\s*\(\s*["“”]?\s*bail mobilité\s*["“”]?\s*\)\s*$',
    re.IGNORECASE,
)
_INCOMPLETE_RE = re.compile(r"^\s*Avail(?:abl)?\s*$", re.IGNORECASE)
_HTML_FRAGMENT_RE = re.compile(r"^\s*<br\s*$", re.IGNORECASE)

_URL_RE = re.compile(r"https?://[^\s<>\"']+|\bwww\.[^\s<>\"']+", re.IGNORECASE)
_COLON_BEFORE_URL_RE = re.compile(r":\s*(?=(?:https?://|www\.))", re.IGNORECASE)
_EMPTY_PARENS_WITH_PUNCT_RE = re.compile(r"\s*\(\s*\)\s*([,.;!?])")
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)

# U+200B, U+0001, U+202D, U+202C, U+2060
_UNICODE_TO_REPLACE = [chr(0x200B), chr(0x1), chr(0x202D), chr(0x202C), chr(0x2060)]

_SEPARATOR_PATTERNS = [
    re.compile(r"\*{3,}"),
    re.compile(r"[—–-]{3,}"),
    re.compile(r"_{3,}"),
    re.compile(r"⇩{2,}"),
    re.compile(r">{4,}"),
]

_CATEGORIES_TO_NEUTRALIZE = {
    "numeric_registration",
    "hotel_exemption",
    "incomplete_fragment",
    "html_fragment",
    "marker_only",
}


def _remove_url(match: re.Match) -> str:
    """Préserve la ponctuation finale qui appartient à la phrase."""
    raw_url = match.group(0)
    trimmed = raw_url.rstrip(".,;:!?)]}")
    return raw_url[len(trimmed):]


def _classify_registration(text: str) -> dict | None:
    matches = list(_REGISTRATION_RE.finditer(text))
    if not matches:
        return None
    if len(matches) != 1:
        return {"category": "ambiguous_multi", "start": matches[0].start()}

    match = matches[0]
    tail = text[match.end():].strip()

    if _NUMBER_RE.fullmatch(tail):
        category = "numeric_registration"
    elif _EXEMPT_RE.fullmatch(tail):
        category = "hotel_exemption"
    elif _MOBILITY_RE.fullmatch(tail):
        category = "mobility_lease"
    elif _INCOMPLETE_RE.fullmatch(tail):
        category = "incomplete_fragment"
    elif _HTML_FRAGMENT_RE.fullmatch(tail):
        category = "html_fragment"
    elif tail == "":
        category = "marker_only"
    else:
        category = "ambiguous"

    return {"category": category, "start": match.start()}


def nlp_clean_v2(description_clean: str) -> str:
    """``description_clean`` → ``description_nlp`` (Notebook 05, cellule 40).

    Les blocs légaux Airbnb, les mentions « Registration Details »
    administratives, les URL, les adresses e-mail, certains caractères Unicode
    invisibles et les séparateurs décoratifs sont neutralisés, puis les espaces
    sont normalisés. La fonction est pure : elle ne modifie rien sur disque.
    """
    source = str(description_clean)

    # 3. Blocs légaux Airbnb
    nlp = "" if any(p.search(source) for p in _LEGAL_PATTERNS) else source

    # 4. Registration Details (les mentions « bail mobilité » sont conservées)
    info = _classify_registration(source)
    if info is not None and info["category"] in _CATEGORIES_TO_NEUTRALIZE:
        nlp = source[: info["start"]].rstrip()

    # 5. URLs
    nlp = _COLON_BEFORE_URL_RE.sub("", nlp)
    nlp = _URL_RE.sub(_remove_url, nlp)
    nlp = _EMPTY_PARENS_WITH_PUNCT_RE.sub(r"\1", nlp)
    nlp = _EMPTY_PARENS_RE.sub("", nlp)

    # 6. Adresses e-mail
    nlp = _EMAIL_RE.sub("", nlp)

    # 7. Caractères Unicode à neutraliser (remplacés par une espace)
    for char in _UNICODE_TO_REPLACE:
        nlp = nlp.replace(char, " ")

    # 8. Séparateurs décoratifs puis normalisation des espaces
    for pattern in _SEPARATOR_PATTERNS:
        nlp = pattern.sub(" ", nlp)
    nlp = _SPACES_RE.sub(" ", nlp).strip()

    return nlp


def prepare_description(raw_description: str | None) -> str:
    """Chemin complet d'inférence : saisie utilisateur → ``description_nlp``."""
    cleaned = clean_text(raw_description if raw_description is not None else "")
    return nlp_clean_v2(cleaned)
