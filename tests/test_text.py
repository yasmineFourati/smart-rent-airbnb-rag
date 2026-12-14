"""Reproductibilité du prétraitement textuel (Notebooks 02 et 05).

Test principal : l'application combinée de ``clean_text`` et de
``nlp_clean_v2`` reproduit la colonne ``description_nlp`` du jeu de données
**sans aucune différence** sur l'ensemble des 40 326 descriptions.
"""

from __future__ import annotations

from src.text import clean_text, nlp_clean_v2, prepare_description


# --- clean_text (Notebook 02) ------------------------------------------------

def test_clean_text_strips_html_and_entities():
    assert clean_text("<b>Studio</b> &amp; calme") == "Studio & calme"


def test_clean_text_normalises_spaces():
    assert clean_text("  a\n\n b\t c  ") == "a b c"


def test_clean_text_empty_values():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("") == ""


def test_clean_text_preserves_accents():
    assert clean_text("Près du métro — Élysée") == "Près du métro — Élysée"


# --- nlp_clean_v2 (Notebook 05) ---------------------------------------------

def test_legal_block_neutralised():
    """Conformément au Notebook 05, une description contenant la mention
    légale Airbnb est intégralement neutralisée (texte vidé)."""
    text = "Bel appartement. For more information, visit our Help Center"
    assert nlp_clean_v2(text) == ""


def test_legal_block_without_mention_is_kept():
    text = "Bel appartement. For more information, see the house rules."
    assert nlp_clean_v2(text) == text


def test_url_removed():
    assert "http" not in nlp_clean_v2("Voir https://exemple.com/page maintenant")
    assert "maintenant" in nlp_clean_v2("Voir https://exemple.com/page maintenant")


def test_url_keeps_trailing_punctuation():
    assert nlp_clean_v2("Site: https://exemple.com.") == "Site."


def test_email_removed():
    assert "@" not in nlp_clean_v2("Contactez-nous à info@example.com merci")


def test_registration_details_neutralised():
    text = "Logement agréable. Registration Details 7510123456789"
    assert nlp_clean_v2(text) == "Logement agréable."


def test_mobility_lease_preserved():
    text = "Disponible : available with a mobility lease only (\"bail mobilité\")"
    cleaned = nlp_clean_v2(text)
    assert "bail mobilité" in cleaned
    assert "Registration" not in cleaned


def test_decorative_separators_removed():
    assert nlp_clean_v2("Titre *** Suite") == "Titre Suite"
    assert nlp_clean_v2("a --- b") == "a b"


def test_invisible_unicode_replaced():
    text = "mot" + chr(0x200B) + "suivant"
    assert nlp_clean_v2(text) == "mot suivant"


def test_prepare_description_combines_both_steps():
    raw = "<p>Bonjour &amp; bienvenue</p> https://spam.example/x"
    assert prepare_description(raw) == "Bonjour & bienvenue"
    assert prepare_description(None) == ""


def test_prepare_description_is_idempotent_on_clean_output():
    """Un texte déjà nettoyé n'est pas altéré une seconde fois."""
    once = prepare_description("Studio calme près du métro.")
    assert prepare_description(once) == once


# --- reproductibilité complète ----------------------------------------------

def test_full_reproduction_on_dataset(dataset):
    """0 différence sur les 40 326 descriptions du jeu de données."""
    reference = dataset["description_nlp"].fillna("").tolist()
    source = dataset["description_clean"].astype(str).tolist()

    differences = [
        index
        for index, (raw, expected) in enumerate(zip(source, reference))
        if nlp_clean_v2(raw) != expected
    ]

    assert len(source) == 40326
    assert differences == [], (
        f"{len(differences)} descriptions reproduites différemment ; "
        f"premier écart à l'index {differences[:5]}"
    )
