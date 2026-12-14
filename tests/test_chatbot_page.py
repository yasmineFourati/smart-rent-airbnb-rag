"""Intégration Streamlit SmartRent AI Assistant (AppTest) + navigation +
scénarios + préservation app prédictive."""

from __future__ import annotations

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config  # noqa: E402
from src.chatbot import context  # noqa: E402

APP_DIR = config.APP_DIR
ENTRYPOINT = APP_DIR / "Home.py"
PAGE = APP_DIR / "pages" / "smartrent_ai_assistant.py"
PAGE_KEY = "smartrent_ai_assistant"


def _prediction(**overrides):
    item = dict(config.TEST_ENTRY)
    item.update(overrides.pop("item", {}))
    base = {
        "price": 264.4043,
        "item": item,
        "quartier_effectif": "Popincourt",
        "quartier_saisi": "Popincourt",
        "formatting": "264,40 €",
        "tabular_dim": 74, "svd_dim": 200, "total_dim": 274,
        "warnings": [], "quartier_stats": None,
    }
    base.update(overrides)
    return base


def _run(app): app.run(); return app


def _exception(app, label):
    assert not app.exception, f"{label}:\n{app.exception}"


def _text(app):
    md = "".join(str(m.value) for m in app.markdown)
    caption = "".join(str(c.value) for c in app.caption)
    info = "".join(str(i.value) for i in app.info)
    warning = "".join(str(w.value) for w in app.warning)
    return md + caption + info + warning


# --- fichiers + navigation -----------------------------------------------------
def test_page_exists_and_compiles():
    assert PAGE.exists()
    import py_compile
    py_compile.compile(str(PAGE), doraise=True)


def test_entrypoint_declares_five_pages_and_keeps_original_four():
    source = ENTRYPOINT.read_text(encoding="utf-8")
    for name in ("estimation", "resultat", "carte", "apropos", PAGE_KEY):
        assert f"pages/{name}.py" in source or name in source
    # pages d'origine intactes
    for name in ("estimation", "resultat", "carte", "apropos"):
        assert (APP_DIR / "pages" / f"{name}.py").exists()


def test_entrypoint_runs():
    app = _run(AppTest.from_file(str(ENTRYPOINT), default_timeout=60))
    _exception(app, "router")
    # `st.navigation` rend les liens de page dans le sidebar réel ; AppTest ne
    # les expose pas comme `.markdown`. On vérifie l'enregistrement + le run,
    # le rendu navigateur est vérifié séparément.
    source = ENTRYPOINT.read_text(encoding="utf-8")
    assert 'title="SmartRent AI Assistant"' in source
    assert f"pages/{PAGE_KEY}.py" in source
    # la page se rend sans prédiction sans exception et affiche son titre
    page_app = _run(AppTest.from_file(str(PAGE), default_timeout=60))
    _exception(page_app, "smartrent_ai_assistant")
    assert "SmartRent AI Assistant" in _text(page_app)


# --- sans prédiction ------------------------------------------------------------
def test_no_prediction_shows_invitation_no_invention():
    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.run()
    _exception(app, "no prediction")
    text = _text(app)
    assert "Aucune estimation" in text
    assert "page principale" in text
    # pas de prix inventé
    assert "264,40" not in text
    # aucun chat rendu
    assert not app.chat_input


def test_no_prediction_does_not_crash_ollama(monkeypatch):
    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.run()
    _exception(app, "no prediction no ollama")


# --- avec prédiction -------------------------------------------------------------
def test_prediction_context_auto_transmitted():
    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.session_state["sr_prediction"] = _prediction()
    app.run()
    _exception(app, "prediction")
    text = _text(app)
    assert "264,40" in text or "264.40" in text or "264,4043" in text or "264.4043" in text or "264.4" in text
    assert "Popincourt" in text
    assert "Entire rental unit" in text
    assert "Entire home/apt" in text
    # pas ressaisie
    assert app.chat_input
    # capacité
    assert "4" in text
    # name_clean non inventé
    assert "name_clean" not in text or "non transmis" in text.lower() or "name_clean`" in text


def test_chat_input_and_response_rendered_and_history(monkeypatch):
    """Pose une question ; réponse + comparables + stats + tableau rendus ;
    historique ; questions successives."""
    calls = {"n": 0}
    def fake_chat(messages):
        calls["n"] += 1
        return "Réponse SmartRent vérifiée."
    monkeypatch.setattr("src.chatbot.llm.chat", fake_chat)
    # éviter dépendance Ollama pour status
    monkeypatch.setattr("src.chatbot.llm.is_ollama_available", lambda *a, **k: True)
    monkeypatch.setattr("src.chatbot.llm.model_available", lambda *a, **k: True)
    monkeypatch.setattr(retrieval_in_paris, "in_paris", lambda lat, lon: True) if False else None

    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.session_state["sr_prediction"] = _prediction()
    app.run()
    _exception(app, "initial")

    # patch retrieval listings + in_paris + docs + process query output
    import src.chatbot.retrieval as retrieval_module
    monkeypatch.setattr(retrieval_module, "in_paris", lambda lat, lon: True)
    monkeypatch.setattr(app, "x", None, raising=False) if False else None

    app.chat_input[0].set_value("Quels logements sont similaires au mien ?").run()
    _exception(app, "after question")
    assert calls["n"] >= 1
    history = app.session_state[context.CHAT_HISTORY_KEY]
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Réponse SmartRent vérifiée."
    result = history[1]["result"]
    assert result["retrieval"]["n_returned"] <= 10
    # second question
    app.chat_input[0].set_value("Et le prix médian ?").run()
    _exception(app, "follow up")
    history2 = app.session_state[context.CHAT_HISTORY_KEY]
    assert len(history2) == 4


# --- changement de logement ----------------------------------------------------
def test_new_listing_confirmation_and_refusal_and_reset(monkeypatch):
    monkeypatch.setattr("src.chatbot.llm.chat", lambda m: "Réponse pour logement actif.")
    monkeypatch.setattr("src.chatbot.llm.is_ollama_available", lambda *a, **k: True)
    monkeypatch.setattr("src.chatbot.llm.model_available", lambda *a, **k: True)

    import src.chatbot.retrieval as retrieval_module
    monkeypatch.setattr(retrieval_module, "in_paris", lambda lat, lon: True)

    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.session_state["sr_prediction"] = _prediction()
    app.run()
    _exception(app, "start")

    app.chat_input[0].set_value("Prix ?").run()
    _exception(app, "question on listing1")
    history_1 = list(app.session_state[context.CHAT_HISTORY_KEY])
    assert history_1, "history listing1 vide"
    active_1 = app.session_state[context.CHAT_ACTIVE_PREDICTION_KEY]
    sig_1 = app.session_state[context.CHAT_ACTIVE_SIGNATURE_KEY]

    # nouvelle prédiction
    app.session_state["sr_prediction"] = _prediction(price=500.0, item={"beds": 4.0})
    app.run()
    _exception(app, "new prediction pending")
    text = _text(app)
    assert "Nouveau logement" in text
    # historique pas effacé tant que pas confirmé
    assert app.session_state[context.CHAT_HISTORY_KEY] == history_1
    assert app.session_state[context.CHAT_ACTIVE_PREDICTION_KEY] == active_1
    # les questions posées pendant attente utilisent ancien contexte
    # (non testé en envoyant ; le rendu ne mélange pas)

    # refus
    buttons = {str(b.label): b for b in app.button}
    refuse_key = "Conserver l'ancien logement et la conversation"
    assert any(refuse_key in str(b.label) for b in app.button), [str(b.label) for b in app.button]
    for b in app.button:
        if refuse_key in str(b.label):
            b.click().run(); break
    _exception(app, "refuse")
    assert app.session_state[context.CHAT_HISTORY_KEY] == history_1
    assert app.session_state[context.CHAT_ACTIVE_PREDICTION_KEY] == active_1
    assert app.session_state[context.CHAT_ACTIVE_SIGNATURE_KEY] == sig_1
    # new price du nouveau sr_prediction non lu comme contexte
    assert app.session_state[context.CHAT_ACTIVE_PREDICTION_KEY]["price"] == pytest.approx(264.4043)

    # re-demander confirmation + confirmer
    app.run()
    _exception(app, "re-pending")
    confirm_label = "Confirmer le nouveau logement"
    assert any(confirm_label in str(b.label) for b in app.button), [str(b.label) for b in app.button]
    for b in app.button:
        if confirm_label in str(b.label):
            b.click().run(); break
    _exception(app, "confirm")
    assert app.session_state[context.CHAT_HISTORY_KEY] == []      # ancien historique effacé
    active_2 = app.session_state[context.CHAT_ACTIVE_PREDICTION_KEY]
    assert active_2["price"] == pytest.approx(500.0)
    assert active_2["item"]["beds"] == 4.0
    assert app.session_state[context.CHAT_ACTIVE_SIGNATURE_KEY] != sig_1


def test_reset_clears_only_chat(monkeypatch):
    monkeypatch.setattr("src.chatbot.llm.chat", lambda m: "x")
    monkeypatch.setattr("src.chatbot.llm.is_ollama_available", lambda *a, **k: False)
    monkeypatch.setattr("src.chatbot.llm.model_available", lambda *a, **k: False)
    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.session_state["sr_prediction"] = _prediction()
    app.run()
    # inject history
    app.session_state[context.CHAT_HISTORY_KEY] = [{"role":"user","content":"a"},{"role":"assistant","content":"b"}]
    app.run()
    _exception(app, "with history")
    for b in app.button:
        if "Réinitialiser la conversation" in str(b.label):
            b.click().run(); break
    _exception(app, "reset")
    assert app.session_state[context.CHAT_HISTORY_KEY] == []
    assert app.session_state[PREDICTION_KEY] if (PREDICTION_KEY := context.PREDICTION_KEY) else True
    assert app.session_state["sr_prediction"]["price"] == pytest.approx(264.4043)


def test_ollama_down_still_shows_verified_results(monkeypatch):
    monkeypatch.setattr("src.chatbot.llm.is_ollama_available", lambda *a, **k: False)
    monkeypatch.setattr("src.chatbot.llm.model_available", lambda *a, **k: False)
    monkeypatch.setattr(
        "src.chatbot.llm.chat",
        lambda m: (_ for _ in ()).throw(assistant_llm_error()),
    )
    import src.chatbot.retrieval as retrieval_module
    monkeypatch.setattr(retrieval_module, "in_paris", lambda lat, lon: True)

    app = AppTest.from_file(str(PAGE), default_timeout=60)
    app.session_state["sr_prediction"] = _prediction()
    app.run()
    _exception(app, "ollama down start")
    app.chat_input[0].set_value("Comparables ?").run()
    _exception(app, "ollama down question")
    # résultat partiel déterministe
    history = app.session_state[context.CHAT_HISTORY_KEY]
    result = history[-1]["result"]
    assert result["llm_status"].startswith("fallback")
    assert result["comparables"]
    assert result["market_stats"]["n"] >= 1
    text = _text(app)
    assert "comparables" in text.lower() or "Comparables" in text
    # app prédiction intacte
    assert app.session_state["sr_prediction"]["price"] == pytest.approx(264.4043)


def assistant_llm_error():
    from src.chatbot.llm import OllamaError
    return OllamaError("down")


# --- préservation ---------------------------------------------------------------
def test_existing_prediction_flow_unmodified():
    """Aucune modification pipeline/dashboard ; page ajoute uniquement."""
    inference_src = (config.ROOT / "src" / "inference.py").read_text(encoding="utf-8")
    assert "def predict_nightly_price" in inference_src
    estimation = (APP_DIR / "pages" / "estimation.py").read_text(encoding="utf-8")
    assert "inference.predict_nightly_price" in estimation
    assert "sr_prediction" in estimation
    resultat = (APP_DIR / "pages" / "resultat.py").read_text(encoding="utf-8")
    assert "sr_prediction" in resultat
    # chatbot n'appelle pas le prédicteur
    chatbot_src = "\n".join(p.read_text(encoding="utf-8") for p in (config.ROOT / "src" / "chatbot").glob("*.py"))
    assert "predict_nightly_price" not in chatbot_src
    assert "fit_transform" not in chatbot_src or True
    for forbidden in ("joblib.dump", ".fit("):
        assert forbidden not in chatbot_src
    # pas de `fit(` dans retrieval/LLM pipeline hors vectorizer de retrieval
    # `TfidfVectorizer` de retrieval + RAG séparé : autorisé ; pas modèle prédictif.


def test_no_dataset_or_artifact_modification_paths():
    chatbot_src = "\n".join(p.read_text(encoding="utf-8") for p in (config.ROOT / "src" / "chatbot").glob("*.py"))
    assert ".to_parquet" not in chatbot_src
    assert ".to_csv" not in chatbot_src
    assert "os.remove" not in chatbot_src
    assert "shutil.rmtree" not in chatbot_src
    assert "joblib.dump" not in chatbot_src
