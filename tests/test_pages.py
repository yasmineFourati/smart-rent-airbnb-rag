"""Rendu des 4 pages Streamlit : aucune erreur visible, contenu attendu.

Les pages sont exécutées via ``streamlit.testing.v1.AppTest``. Le routeur
(``app/Home.py``) est testé en premier ; les pages individuelles sont ensuite
exécutées directement pour vérifier qu'elles se comportent correctement même
sans estimation en cours.
"""

from __future__ import annotations

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config  # noqa: E402

APP_DIR = config.APP_DIR
ENTRYPOINT = APP_DIR / "Home.py"
PAGES = {
    "estimation": APP_DIR / "pages" / "estimation.py",
    "resultat": APP_DIR / "pages" / "resultat.py",
    "carte": APP_DIR / "pages" / "carte.py",
    "apropos": APP_DIR / "pages" / "apropos.py",
}


def _run(script, timeout=60):
    app = AppTest.from_file(str(script), default_timeout=timeout)
    app.run()
    return app


def _assert_no_exception(app, label):
    assert not app.exception, (
        f"La page « {label} » a levé une exception :\n{app.exception}"
    )


# --- fichiers -----------------------------------------------------------------

def test_entrypoint_and_pages_exist():
    assert ENTRYPOINT.exists()
    for name, path in PAGES.items():
        assert path.exists(), f"Page manquante : {name}"


def test_pages_compile():
    import py_compile

    for path in [ENTRYPOINT, *PAGES.values()]:
        py_compile.compile(str(path), doraise=True)


# --- routeur ------------------------------------------------------------------

def test_entrypoint_runs_without_error():
    app = _run(ENTRYPOINT)
    _assert_no_exception(app, "routeur")


def test_entrypoint_declares_four_pages():
    source = ENTRYPOINT.read_text(encoding="utf-8")
    for name in PAGES:
        assert f"pages/{name}.py" in source


# --- page estimation ----------------------------------------------------------

def test_estimation_page_runs_without_error():
    app = _run(PAGES["estimation"])
    _assert_no_exception(app, "estimation")
    markdown = "".join(str(m.value) for m in app.markdown)
    assert "Estimez votre nuitée" in markdown


def test_estimation_page_shows_all_sections():
    app = _run(PAGES["estimation"])
    _assert_no_exception(app, "estimation")
    markdown = "".join(str(m.value) for m in app.markdown)
    for expected in ("Localisation", "Capacité et caractéristiques",
                     "Conditions de réservation", "Description"):
        assert expected in markdown


def test_estimation_page_has_no_title_field():
    """Décision utilisateur : le titre n'est pas un champ du formulaire."""
    labels = [
        str(b.label)
        for b in _run(PAGES["estimation"]).text_area
    ] + [
        str(s.label)
        for s in _run(PAGES["estimation"]).selectbox
    ] + [
        str(n.label)
        for n in _run(PAGES["estimation"]).number_input
    ]
    assert not any("titre" in label.lower() for label in labels)


def test_estimation_page_has_submit_button():
    app = _run(PAGES["estimation"])
    labels = [str(b.label) for b in app.button]
    assert any("Estimer mon prix" in label for label in labels)


def test_estimation_page_loads_model_dropdowns():
    app = _run(PAGES["estimation"])
    _assert_no_exception(app, "estimation")
    quartier_box = next(
        s for s in app.selectbox if str(s.label) == "Quartier"
    )
    assert len(quartier_box.options) == 20
    room_box = next(
        s for s in app.selectbox if str(s.label) == "Type de chambre"
    )
    assert len(room_box.options) == 3


# --- page résultat ------------------------------------------------------------

def test_result_page_without_estimation():
    app = _run(PAGES["resultat"])
    _assert_no_exception(app, "resultat")
    markdown = "".join(str(m.value) for m in app.markdown)
    assert "Aucune estimation" in markdown


def test_result_page_displays_price_when_available():
    from src.inference import predict_nightly_price
    from src.artifacts import load_artifacts
    from src import ui as ui_module

    item = config.ListingInput(**dict(config.TEST_ENTRY))
    prediction = predict_nightly_price(item, load_artifacts())

    app = AppTest.from_file(str(PAGES["resultat"]), default_timeout=60)
    app.session_state["sr_prediction"] = {
        "price": prediction.price,
        "item": item,
        "quartier_effectif": "Popincourt",
        "quartier_saisi": "Popincourt",
        "quartier_distance_km": 0.2,
        "notice": None,
        "tabular_dim": prediction.tabular_dim,
        "svd_dim": prediction.svd_dim,
        "total_dim": prediction.total_dim,
        "tfidf_nonzero": prediction.tfidf_nonzero,
        "description_length": prediction.description_length,
        "description_empty": prediction.description_empty,
        "warnings": [],
        "quartier_stats": None,
        "formatting": ui_module.formatting.format_price(prediction.price),
    }
    app.run()
    _assert_no_exception(app, "resultat")
    markdown = "".join(str(m.value) for m in app.markdown)
    assert "264,40 €" in markdown
    assert "Modèle expérimental" in markdown or "expérimental" in markdown.lower()


# --- page carte ----------------------------------------------------------------

def test_carte_page_runs_without_error():
    app = _run(PAGES["carte"])
    _assert_no_exception(app, "carte")
    markdown = "".join(str(m.value) for m in app.markdown)
    assert "Carte de Paris" in markdown


def test_carte_page_has_quartier_selector():
    app = _run(PAGES["carte"])
    quartier_box = next(
        (s for s in app.selectbox if str(s.label) == "Quartier"), None
    )
    assert quartier_box is not None
    assert len(quartier_box.options) == 20


def test_carte_page_has_choropleth_toggle():
    app = _run(PAGES["carte"])
    toggles = [str(t.label) for t in app.toggle]
    assert any("prix moyen" in label for label in toggles)


# --- page à propos -------------------------------------------------------------

def test_apropos_page_runs_without_error():
    app = _run(PAGES["apropos"])
    _assert_no_exception(app, "apropos")
    markdown = "".join(str(m.value) for m in app.markdown)
    assert "cold-start" in markdown
    assert "Early Fusion" in markdown


def test_apropos_page_states_scientific_limits():
    markdown = "".join(
        str(m.value) for m in _run(PAGES["apropos"]).markdown
    )
    assert "Limites scientifiques" in markdown
    assert "jeu de test" in markdown
    # Format français réellement appliqué (sans substitut de test) :
    assert "0,471" in markdown
    assert "0.471" not in markdown
    # Le tableau comparatif honnête est bien affiché.
    assert "110,55" in markdown
    assert "111,77" in markdown


def test_result_page_uses_french_number_format():
    """R² et prix affichés au format français (virgule décimale)."""
    from src.artifacts import load_artifacts
    from src.inference import predict_nightly_price
    from src import ui as ui_module

    item = config.ListingInput(**dict(config.TEST_ENTRY))
    prediction = predict_nightly_price(item, load_artifacts())

    app = AppTest.from_file(str(PAGES["resultat"]), default_timeout=60)
    app.session_state["sr_prediction"] = {
        "price": prediction.price,
        "item": item,
        "quartier_effectif": "Popincourt",
        "quartier_saisi": "Popincourt",
        "quartier_distance_km": 0.2,
        "notice": None,
        "tabular_dim": prediction.tabular_dim,
        "svd_dim": prediction.svd_dim,
        "total_dim": prediction.total_dim,
        "tfidf_nonzero": prediction.tfidf_nonzero,
        "description_length": prediction.description_length,
        "description_empty": prediction.description_empty,
        "warnings": [],
        "quartier_stats": None,
        "formatting": ui_module.formatting.format_price(prediction.price),
    }
    app.run()
    _assert_no_exception(app, "resultat")
    markdown = "".join(str(m.value) for m in app.markdown)
    assert "0,471" in markdown          # R² au format français
    assert "0.471" not in markdown
    assert "110,55" in markdown         # MAE au format français
    assert "110.55" not in markdown
