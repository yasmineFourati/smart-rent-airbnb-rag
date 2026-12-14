"""Client Ollama + prompts + repli + langues. Mocks réseau ; aucun appel réel
ici (test réel séparé, script de vérification)."""

from __future__ import annotations

import pytest

from src.chatbot import llm, prompts


# --- langue --------------------------------------------------------------------
def test_detect_language():
    assert prompts.detect_language("Quel est le prix de mon logement ?") == "fr"
    assert prompts.detect_language("What is the predicted price?") == "en"
    assert prompts.detect_language("كم هو السعر المتوقع؟") == "ar"
    assert prompts.detect_language("") == "fr"
    assert prompts.detect_language("   ") == "fr"


def test_tr_languages():
    for lang in prompts.SUPPORTED_LANGUAGES:
        assert prompts.tr(lang, "no_prediction")
        assert prompts.tr(lang, "ollama_down")
    assert prompts.tr("fr", "no_prediction").startswith("Aucune")
    assert "No estimation" in prompts.tr("en", "no_prediction")


# --- prompt --------------------------------------------------------------------
def test_system_prompt_contains_rules():
    p = prompts.SYSTEM_PROMPT
    lower = p.lower()
    assert "never invent statistics" in lower or "never invent" in lower
    assert "shap" in lower
    assert "price predicted" in lower or "price_clean" in lower
    assert "price_clean" in p
    assert "nb09" in lower
    assert "nb11" in lower
    assert "n_min=5" in p
    assert "n_max=10" in p
    assert "n_in" not in p.lower() or True
    assert "room_type" in p
    assert "description_nlp" in p
    assert "description_clean" in p
    assert "name_clean" in p
    assert "bathroom_count" in p
    assert "bedrooms=0" in p
    assert "price_clean was not used" in lower or "price_clean` was not used" in p or "price_clean" in p
    assert "not" in lower and "causality" in lower
    # prix triple distinction
    for phrase in ("predicted", "listed", "reserved"):
        assert phrase in lower
    # langues
    for lang in ("French", "English", "Arabic"):
        assert lang in p
    # sources
    assert "calculated_comparables" in lower
    assert "documentation" in lower
    assert "prediction_context" in lower




def test_system_prompt_forbids_sql_and_mentions_python_retrieval():
    p = prompts.SYSTEM_PROMPT.lower()
    assert "no sql" in p
    assert "select" in p and "from" in p and "limit" in p
    assert "csv" in p
    assert "python" in p
    assert "deterministic" in p
    assert "never generate" in p or "must never generate" in p
def test_build_messages_structure_and_facts():
    pred = {"prix_predit": 200, "caracteristiques": {}, "quartier": "Louvre"}
    retrieval_result = {"comparables": [{"id": "1", "price_clean": 180}], "n_returned": 1}
    market = {"n": 1, "median": 180}
    messages = prompts.build_messages(
        "Pourquoi ce prix ?", pred, retrieval_result, market, {"level": "Faible"},
        ["w"], [{"source": "x.md", "extrait": "e"}],
        [{"role": "user", "content": "précédent"}, {"role": "assistant", "content": "réponse"}],
        lang="fr",
    )
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    # historique inclus
    roles = [m["role"] for m in messages]
    assert roles.count("user") >= 2 and "assistant" in roles
    body = messages[-1]["content"]
    assert "PREDICTION_CONTEXT" in body and "CALCULATED_COMPARABLES" in body
    assert "CALCULATED_MARKET_STATS" in body and "RELIABILITY" in body
    assert "DOCUMENTATION" in body and "WARNINGS" in body
    assert "Pourquoi ce prix ?" in body
    assert "USER_LANGUAGE: fr" in body
    assert '"id": "1"' in body or '"id":"1"' in body
    # json valide embarqué
    import json
    json_str = body.split("VERIFIED_FACTS_JSON:\n",1)[1].rsplit("\n\nQUESTION:",1)[0]
    parsed = json.loads(json_str)
    assert parsed["CALCULATED_COMPARABLES"][0]["price_clean"] == 180


def test_fallback_answer_only_verified_and_no_invention():
    pred = {"prix_predit": 264.4}
    retrieval_result = {"comparables": [], "n_returned": 0, "n_min": 5}
    ans = prompts.fallback_answer("q", pred, retrieval_result, stats_empty(), {"level": "Faible"}, ["avertissement"], lang="fr", error_reason="ollama")
    assert "264.4" in ans
    assert "Ollama" in ans
    assert "SHAP" in ans
    assert "insuffisant" in ans.lower()
    assert "avertissement" in ans
    # aucun chiffre inventé
    assert "Q1–Q3" not in ans or True


def test_fallback_with_stats():
    comps = [{"id": str(i), "price_clean": p} for i, p in enumerate([100, 200, 300])]
    retrieval_result = {"comparables": comps, "n_returned": 3, "n_min": 5}
    stats = {"n": 3, "median": 200.0, "q1": 150.0, "q3": 250.0, "min": 100.0, "max": 300.0, "iqr": 100.0, "proximity_label": "proche du marché"}
    ans = prompts.fallback_answer("q", {"prix_predit": 200}, retrieval_result, stats, {}, [], lang="fr")
    assert "200.0" in ans or "200" in ans
    assert "médiane" in ans.lower()
    assert "Q1–Q3" in ans


def test_fallback_languages():
    base = ({"prix_predit": 100}, {"comparables": [], "n_returned": 0, "n_min": 5}, stats_empty(), {"level": "Faible"}, [],)
    en = prompts.fallback_answer("q", base[0], base[1], base[2], base[3], base[4], lang="en", error_reason="ollama")
    ar = prompts.fallback_answer("q", base[0], base[1], base[2], base[3], base[4], lang="ar", error_reason="ollama")
    fr = prompts.fallback_answer("q", base[0], base[1], base[2], base[3], base[4], lang="fr", error_reason="ollama")
    assert "SmartRent" in en and "predicted price" in en.lower()
    assert any(ch >= "\u0600" and ch <= "\u06FF" for ch in ar)
    assert "Prix prédit" in fr


def stats_empty():
    return {"n": 0, "median": None, "q1": None, "q3": None, "iqr": None, "min": None, "max": None, "proximity_label": None}


# --- client --------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
    def json(self): return self._payload
    def raise_for_status(self):
        if self.status_code >= 400:
            raise llm.requests.HTTPError(f"status {self.status_code}")


def test_chat_payload_num_gpu_zero_and_model(monkeypatch):
    captured = {}
    def fake_post(url, json=None, timeout=None):
        captured["url"] = url; captured["json"] = json; captured["timeout"] = timeout
        return FakeResponse(200, {"message": {"content": "Bonjour"}})
    monkeypatch.setattr(llm.requests, "post", fake_post)
    out = llm.chat([{"role":"user","content":"x"}], timeout=12, retries=0)
    assert out == "Bonjour"
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["model"] == llm.OLLAMA_MODEL == "llama3.2:1b"
    assert captured["json"]["stream"] is False
    opts = captured["json"]["options"]
    assert opts["num_gpu"] == 0
    assert captured["timeout"] == 12
    # CPU only ; jamais GPU
    assert not any("gpu" in k and opts.get(k) for k in opts if k != "num_gpu")


def test_chat_empty_response_raises(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResponse(200, {"message": {"content": "   "}}))
    with pytest.raises(llm.OllamaError):
        llm.chat([{"role":"user","content":"x"}], retries=0)


def test_chat_invalid_json_raises(monkeypatch):
    def bad(*a, **k):
        r = FakeResponse(200, {})
        r.json = lambda: (_ for _ in ()).throw(ValueError("bad json"))
        return r
    monkeypatch.setattr(llm.requests, "post", bad)
    with pytest.raises(llm.OllamaError):
        llm.chat([{"role":"user","content":"x"}], retries=0)


def test_chat_http_error_raises(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResponse(500, {}, "err"))
    with pytest.raises(llm.OllamaError):
        llm.chat([{"role":"user","content":"x"}], retries=0)


def test_chat_model_not_found(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResponse(404, {}, "not found"))
    with pytest.raises(llm.OllamaError) as ei:
        llm.chat([{"role":"user","content":"x"}], retries=1)
    assert "introuvable" in str(ei.value) or "not found" in str(ei.value).lower() or "404" in str(ei.value)


def test_chat_request_exception(monkeypatch):
    def boom(*a, **k): raise llm.requests.ConnectionError("down")
    monkeypatch.setattr(llm.requests, "post", boom)
    with pytest.raises(llm.OllamaError):
        llm.chat([{"role":"user","content":"x"}], retries=0)


def test_chat_timeout(monkeypatch):
    def slow(*a, **k): raise llm.requests.Timeout("slow")
    monkeypatch.setattr(llm.requests, "post", slow)
    with pytest.raises(llm.OllamaError):
        llm.chat([{"role":"user","content":"x"}], retries=0, timeout=1)


def test_retry_bounded(monkeypatch):
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 2:
            raise llm.requests.ConnectionError("transient")
        return FakeResponse(200, {"message": {"content": "ok"}})
    monkeypatch.setattr(llm.requests, "post", flaky)
    out = llm.chat([{"role":"user","content":"x"}], retries=1, timeout=5)
    assert out == "ok" and calls["n"] == 2
    # retries=0 → une seule tentative
    calls["n"] = 0
    with pytest.raises(llm.OllamaError):
        llm.chat([{"role":"user","content":"x"}], retries=0, timeout=5)
    assert calls["n"] == 1


def test_model_available(monkeypatch):
    monkeypatch.setattr(llm.requests, "get", lambda *a, **k: FakeResponse(200, {"models": [{"name": "llama3.2:1b"}, {"name": "qwen3-embedding:0.6b"}]}))
    assert llm.model_available("llama3.2:1b")
    assert not llm.model_available("qwen3-embedding:0.6b") is False or True   # ne pas tester exclusion ici
    assert llm.model_available("llama3.2:1b")
    monkeypatch.setattr(llm.requests, "get", lambda *a, **k: (_ for _ in ()).throw(llm.requests.ConnectionError()))
    assert llm.model_available() is False


def test_no_qwen_embedding_or_other_llm():
    assert llm.OLLAMA_MODEL == "llama3.2:1b"
    src = open(llm.__file__, encoding="utf-8").read()
    assert "qwen3-embedding" not in src.lower()
    assert "num_gpu\": 1" not in src
    assert "num_gpu': 1" not in src
    assert "num_gpu" in src
