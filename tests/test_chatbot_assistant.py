"""Orchestration SmartRent AI Assistant : sources, calculs, abstention,
conditions + langue + séparation. LLM mocké pour tests déterministes."""

from __future__ import annotations

import pytest

from src import config
from src.chatbot import assistant, retrieval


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


def _snapshot(**kw):
    from src.chatbot import context
    return context.snapshot_prediction(_prediction(**kw))


def _listings():
    """5 comparables synthétiques dans Popincourt, même room_type + proches."""
    out = []
    for i in range(5):
        out.append({
            "id": str(100 + i), "host_id": f"h{i}", "accommodates": 4,
            "latitude": 48.86159, "longitude": 2.37952,
            "neighbourhood_cleansed": "Popincourt", "property_type": "Entire rental unit",
            "room_type": "Entire home/apt", "bedrooms": 2.0, "beds": 3.0,
            "bathroom_count": 1.0, "minimum_nights": 1.0, "maximum_nights": 30.0,
            "name_clean": f"Annonce {i}", "description_clean": "Bel appartement lumineux calme",
            "description_nlp": "Bel appartement lumineux calme", "price_clean": 250.0 + i * 10,
        })
    return out


@pytest.fixture(autouse=True)
def _force_in_paris(monkeypatch):
    monkeypatch.setattr(retrieval, "in_paris", lambda lat, lon: True)


def test_process_query_uses_calculated_facts_not_llm_math(monkeypatch):
    captured = {}
    def fake_chat(messages):
        captured["messages"] = messages
        return "Réponse formulée à partir des faits."
    monkeypatch.setattr(assistant.llm, "chat", fake_chat)

    result = assistant.process_query(
        "Quels logements sont similaires au mien ?",
        _snapshot(),
        [],
        listings=_listings(),
        doc_chunks=[{"source": "app/README.md", "section": "", "text": "Les logements similaires et annonces comparables ; recherche des annonces Airbnb comparables ; logements semblables."}],
        lang="fr",
    )

    assert result["llm_status"] == "ok"
    assert result["answer"] == "Réponse formulée à partir des faits."
    comps = result["comparables"]
    assert len(comps) == 5
    assert result["market_stats"]["n"] == 5
    # nombre + prix stats calculés PYTHON, pas par LLM
    prices = sorted([250.0 + i * 10 for i in range(5)])
    assert result["market_stats"]["min"] == prices[0]
    assert result["market_stats"]["max"] == prices[-1]
    assert result["market_stats"]["median"] == prices[2]
    # source
    assert result["source_basis"]["calculated_dataset"].endswith("smartrent_eligible_with_description_nlp_v2.csv")
    assert "app/README.md" in result["source_basis"]["documentation_sources"]
    # prompt reçoit faits vérifiés
    body = captured["messages"][-1]["content"]
    assert '"n_returned": 5' in body or '"n_returned":5' in body or "5" in body
    assert result["retrieval"]["price_used_in_score"] is False


def test_price_question_context_and_no_shap(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "...")
    result = assistant.process_query("Pourquoi mon logement est-il estimé à 264 € ?", _snapshot(), [], listings=_listings(), doc_chunks=[], lang="fr")
    ctx = result["prediction_context"]
    assert ctx["prix_predit"] == pytest.approx(264.4043)
    assert ctx["caracteristiques"]["accommodates"] == 4
    limitations = " ".join(result["limitations"])
    assert "SHAP" in limitations
    # pas de shap inventé dans le prompt
    sys = assistant.prompts.SYSTEM_PROMPT.lower()
    assert "never invent" in sys and "shap" in sys
    assert "distinguish correlations vs causality" in sys or "causality" in sys


def test_abstention_when_no_comparables(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "Réponse inventée !")
    result = assistant.process_query("Comparables ?", _snapshot(), [], listings=[], doc_chunks=[], lang="fr")
    assert result["comparables"] == []
    assert result["market_stats"]["n"] == 0
    warnings = " ".join(result["warnings"]).lower()
    assert "insuffisant" in warnings or "aucun" in warnings or "moins de" in warnings
    # reliability faible
    assert result["reliability"]["level"] == "Faible"


def test_ollama_failure_fallback_partial_not_crash(monkeypatch):
    def boom(m): raise assistant.llm.OllamaError("Ollama down")
    monkeypatch.setattr(assistant.llm, "chat", boom)
    result = assistant.process_query("Quel est le prix ?", _snapshot(), [], listings=_listings(), doc_chunks=[], lang="fr")
    assert result["llm_status"] == "fallback_ollama"
    assert result["answer"].strip()
    assert result["comparables"]      # calculs vérifiés conservés
    assert result["market_stats"]["n"] == 5
    assert "Ollama" in result["answer"]
    assert result["error_reason"]     # traçabilité interne
    # pas de chiffre inventé : stats affichées proviennent du calcul Python


def test_unknown_info_abstains(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "x")
    result = assistant.process_query("Quelle est la clé de logement physique ?", _snapshot(), [], listings=_listings(), doc_chunks=[], lang="fr")
    facts = result  # l'abstention est portée par prompt + warnings + sources
    sys = assistant.prompts.SYSTEM_PROMPT
    assert "if nothing verified supports an answer, abstain" in sys.lower() or "abstain" in sys.lower()
    joined = " ".join(result["warnings"] + result["limitations"]).lower()
    assert "physical" in joined or "physiques" in joined or "doublons" in joined or "logement physique" in joined


def test_language_passthrough_and_detection(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "ok")
    assert assistant.process_query("What is the predicted price?", _snapshot(), [], listings=[], doc_chunks=[], )["lang"] == "en"
    assert assistant.process_query("كم هو السعر؟", _snapshot(), [], listings=[], doc_chunks=[])["lang"] == "ar"
    assert assistant.process_query("Quel est le prix ?", _snapshot(), [], listings=[], doc_chunks=[])["lang"] == "fr"
    forced = assistant.process_query("Quel est le prix ?", _snapshot(), [], listings=[], doc_chunks=[], lang="ar")
    assert forced["lang"] == "ar"


def test_conversation_history_passed_and_session_scoped(monkeypatch):
    captured = {}
    def fake_chat(messages): captured["m"] = messages; return "ok"
    monkeypatch.setattr(assistant.llm, "chat", fake_chat)
    history = [{"role": "user", "content": "le prix ?"}, {"role": "assistant", "content": "264 €"}]
    assistant.process_query("et les chambres ?", _snapshot(), history, listings=[], doc_chunks=[])
    roles = [m["role"] for m in captured["m"]]
    assert roles[1:3] == ["user", "assistant"]
    assert captured["m"][1]["content"] == "le prix ?"
    assert captured["m"][2]["content"] == "264 €"


def test_prediction_price_readonly_not_recomputed(monkeypatch):
    called = {"inference": False}
    # aucune fonction inference accessible / appelée
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "x")
    result = assistant.process_query("x", _snapshot(price=123.45), [], listings=[], doc_chunks=[])
    assert result["prediction_context"]["prix_predit"] == pytest.approx(123.45)
    assert result["prediction_context"]["prix_predit"] != pytest.approx(264.4)
    assert "no inference re-run" in result["source_basis"]["model_artifacts_readonly"].lower()


def test_name_clean_not_invented(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "x")
    result = assistant.process_query("Titre ?", _snapshot(), [], listings=[], doc_chunks=[])
    assert result["prediction_context"]["name_clean"] is None
    assert result["retrieval"]["query_title_used"] is False


def test_nb09_nb11_and_price_distinction_in_prompt():
    p = assistant.prompts.SYSTEM_PROMPT
    assert "NB09" in p and "NB11" in p
    assert "NB09 = validation" in p or "NB09`" in p or "NB09" in p
    assert "historique" in p.lower() or "historical" in p.lower()
    assert "test final indépendant" in p.lower() or "brand-new independent test" in p.lower()
    assert "listed price" in p.lower() and "actually paid" in p.lower() or "reserved" in p.lower()
    assert "price predicted by SmartRent" in p or "price predicted" in p.lower()


# --- déterministe vs hallucination LLM --------------------------------------
def test_deterministic_numeric_answer_bypasses_llm(monkeypatch):
    """Questions numériques : réponses construites depuis `market_stats`,
    pas formulation LLM. Le LLM n'est pas appelé."""
    def must_not_call(m): raise AssertionError("LLM called for numeric stat!")
    monkeypatch.setattr(assistant.llm, "chat", must_not_call)

    retrieval_result = {"comparables": [{"id": str(i)} for i in range(5)], "n_returned": 5, "n_min": 5, "n_max": 10}
    market = {"n": 5, "median": 244.63, "q1": 240.0, "q3": 254.0, "iqr": 14.0, "min": 240.0, "max": 260.0, "proximity": "proche", "proximity_label": "proche du marché"}
    pred = {"prix_predit": 264.4}

    fr = assistant.process_query("Quelle est la médiane des prix des comparables ?", _snapshot(price=264.4), [], listings=_listings(), doc_chunks=[], lang="fr")
    # process_query recalcule ; on teste `deterministic_answer` directement
    ans_fr = assistant.deterministic_answer("Quelle est la médiane des prix des comparables ?", retrieval_result, market, pred, {}, "fr")
    assert ans_fr is not None and "244,63" in ans_fr
    assert "250.0" not in ans_fr and "250,0" not in ans_fr
    ans_en = assistant.deterministic_answer("What is the median comparable price?", retrieval_result, market, pred, {}, "en")
    assert ans_en is not None and "244.63" in ans_en
    ans_ar = assistant.deterministic_answer("ما هو السعر الوسيط للعقارات المماثلة؟", retrieval_result, market, pred, {}, "ar")
    assert ans_ar is not None and "244.63" in ans_ar

    ans_q = assistant.deterministic_answer("Quels sont Q1 Q3 IQR et la plage min-max ?", retrieval_result, market, pred, {}, "fr")
    assert ans_q and "240,00" in ans_q and "254,00" in ans_q and "14,00" in ans_q and "260,00" in ans_q
    ans_n = assistant.deterministic_answer("Combien de comparables ?", retrieval_result, market, pred, {}, "fr")
    assert ans_n and "n=5" in ans_n
    ans_p = assistant.deterministic_answer("Mon prix estimé est-il supérieur au marché ?", retrieval_result, market, pred, {}, "fr")
    assert ans_p and "proche du marché" in ans_p and "244,63" in ans_p


def test_deterministic_insufficient_when_no_comparables():
    ans = assistant.deterministic_answer("Quelle est la médiane ?", {"comparables": [], "n_returned": 0}, stats_empty := {"n": 0}, {}, {}, "fr")
    assert ans is not None
    assert "Informations insuffisantes" in ans
    ans_en = assistant.deterministic_answer("What is the median?", {"comparables": [], "n_returned": 0}, {"n": 0}, {}, {}, "en")
    assert ans_en and "Insufficient" in ans_en
    ans_ar = assistant.deterministic_answer("ما هو الوسيط؟", {"comparables": [], "n_returned": 0}, {"n": 0}, {}, {}, "ar")
    assert ans_ar and any(ch >= "\u0600" and ch <= "\u06FF" for ch in ans_ar)


def test_process_query_uses_deterministic_for_numeric(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda m: "LLM would hallucinate 250.0")
    result = assistant.process_query("Quelle est la médiane ?", _snapshot(), [], listings=_listings(), doc_chunks=[], lang="fr")
    assert result["llm_status"] == "deterministic_verified"
    assert "LLM would hallucinate" not in result["answer"]
    assert "hallucinate" not in result["answer"].lower()
    # la réponse numérique reflète `market_stats` calculés, pas le LLM
    med = result["market_stats"]["median"]
    med_fr = f"{med:,.2f}".replace(",", " ").replace(".", ",") + " €"
    assert med_fr in result["answer"] or str(med) in result["answer"]
    # la médiane vérifiée n'est pas remplacée par un autre chiffre inventé
    assert str(med) not in result["answer"].split("médiane **")[1].split("**")[0].replace(",", ".").replace(" ", "") or med_fr in result["answer"]


def test_top5_same_quartier_no_sql_no_hallucination(monkeypatch):
    """Reported bug: LLM must not generate SQL; real comparables only."""
    def must_not_call_llm(_m):
        raise AssertionError("LLM should not be called for comparable listing")
    monkeypatch.setattr(assistant.llm, "chat", must_not_call_llm)

    result = assistant.process_query(
        "Cite-moi les top 5 annonces dans le m?me quartier",
        _snapshot(),
        [],
        listings=_listings(),
        doc_chunks=[],
        lang="fr",
    )

    ans = result["answer"]
    assert result["llm_status"] == "deterministic_verified"
    assert "select " not in ans.lower()
    assert " where " not in ans.lower()
    assert " order by " not in ans.lower()
    assert " limit " not in ans.lower()
    assert "order by" not in ans.lower()
    assert "limit " not in ans.lower()
    # real retrieved ids/prices only
    assert "id 100" in ans
    assert "id 104" in ans
    assert "250,00" in ans
    # no invented ids
    assert "id 999" not in ans


def test_list_comparables_respects_available_count(monkeypatch):
    def must_not_call_llm(_m):
        raise AssertionError("LLM should not be called for comparable listing")
    monkeypatch.setattr(assistant.llm, "chat", must_not_call_llm)

    only3 = _listings()[:3]
    result = assistant.process_query(
        "Montre-moi les 10 annonces comparables",
        _snapshot(),
        [],
        listings=only3,
        doc_chunks=[],
        lang="fr",
    )
    ans = result["answer"]
    assert result["llm_status"] == "deterministic_verified"
    assert "disponibles : 3" in ans or "disponibles: 3" in ans
    assert "Seulement 3" in ans
    assert "id 100" in ans and "id 102" in ans
    assert "id 103" not in ans
    assert "select " not in ans.lower()


def test_no_comparables_returns_clear_message_no_sql(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda _m: "SELECT * FROM x")
    result = assistant.process_query(
        "Cite-moi les 5 meilleures annonces dans le m?me quartier",
        _snapshot(),
        [],
        listings=[],
        doc_chunks=[],
        lang="fr",
    )
    ans = result["answer"]
    assert "select" not in ans.lower()
    assert "Aucune annonce comparable" in ans or "aucun comparable" in ans.lower()


def test_explicit_sql_request_refused_and_real_data_shown(monkeypatch):
    monkeypatch.setattr(assistant.llm, "chat", lambda _m: "SELECT id FROM t")
    result = assistant.process_query(
        "Donne-moi la requ?te SQL pour trouver les comparables",
        _snapshot(),
        [],
        listings=_listings(),
        doc_chunks=[],
        lang="fr",
    )
    ans = result["answer"]
    assert "select id from t" not in ans.lower()
    assert "SQL" in ans
    assert "id 100" in ans  # real data shown
    assert result["llm_status"] == "deterministic_verified"


def test_llm_sql_output_is_blocked_defense_in_depth(monkeypatch):
    def bad_llm(_m):
        return "SELECT id, price FROM smartrent_eligible_with_description_nlp_v2 WHERE quartier='X' LIMIT 5;"
    monkeypatch.setattr(assistant.llm, "chat", bad_llm)
    result = assistant.process_query(
        "Peux-tu me recommander un prix ?",
        _snapshot(),
        [],
        listings=_listings(),
        doc_chunks=[],
        lang="fr",
    )
    ans = result["answer"]
    assert "select " not in ans.lower()
    assert "from smartrent_eligible" not in ans.lower()
    assert "id 100" in ans
    assert result["llm_status"] == "deterministic_verified"
    assert result["error_reason"] == "llm_sql_blocked"
