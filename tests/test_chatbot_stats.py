"""Statistiques de marché + fiabilité + proximité + avertissements."""

from __future__ import annotations

import pytest

from src.chatbot import stats
from src.chatbot.retrieval import N_MIN, N_MAX


def _c(i, price, **kw):
    base = {
        "id": str(i), "host_id": f"h{i}", "price_clean": price,
        "name_clean": "x", "quartier": "Louvre", "property_type": "Entire rental unit",
        "room_type": "Entire home/apt", "accommodates": 2, "bedrooms": 1, "beds": 1,
        "bathroom_count": 1, "distance_m": 100, "score": 0.5,
        "similarity_structurelle": 0.5, "text_score": 0.5, "same_quartier": True,
    }
    base.update(kw); return base


def test_percentile_linear_inclusive():
    v = [10.0, 20.0, 30.0, 40.0]
    assert stats.percentile(v, 0.25) == pytest.approx(17.5)
    assert stats.percentile(v, 0.5) == pytest.approx(25.0)
    assert stats.percentile(v, 0.75) == pytest.approx(32.5)
    assert stats.percentile([5.0], 0.25) == 5.0
    assert stats.percentile([], 0.5) is None


def test_market_stats_known():
    comps = [_c(i, p) for i, p in enumerate([10, 20, 30, 40])]
    s = stats.market_stats(comps, predicted_price=25)
    assert s["n"] == 4
    assert s["median"] == pytest.approx(25.0)
    assert s["q1"] == pytest.approx(17.5)
    assert s["q3"] == pytest.approx(32.5)
    assert s["iqr"] == pytest.approx(15.0)
    assert s["min"] == 10.0 and s["max"] == 40.0
    assert s["q1_q3_range"] == {"low": 17.5, "high": 32.5}
    assert s["proximity"] == "proche"     # Q1 ≤ prix ≤ Q3
    assert s["scope"].startswith("comparables sélectionnés")


def test_proximity_thresholds():
    comps = [_c(i, p) for i, p in enumerate([10, 20, 30, 40])]
    q1 = stats.percentile(sorted([10, 20, 30, 40.0]), .25)
    q3 = stats.percentile(sorted([10, 20, 30, 40.0]), .75)
    assert stats.market_stats(comps, predicted_price=q1 - 1)["proximity"] == "inférieur"
    assert stats.market_stats(comps, predicted_price=q1)["proximity"] == "proche"
    assert stats.market_stats(comps, predicted_price=q3)["proximity"] == "proche"
    assert stats.market_stats(comps, predicted_price=q3 + 1)["proximity"] == "supérieur"
    assert stats.market_stats(comps, predicted_price=q1 - 1)["proximity_label"] == "inférieur au marché"
    assert stats.market_stats(comps, predicted_price=q3 + 1)["proximity_label"] == "supérieur au marché"


def test_no_prediction_no_proximity():
    comps = [_c(1, 100)]
    s = stats.market_stats(comps, predicted_price=None)
    assert s["proximity"] is None
    assert s["n"] == 1


def test_empty_returns_none_not_zero():
    s = stats.market_stats([], predicted_price=100)
    assert s["n"] == 0
    for k in ("median","q1","q3","iqr","min","max","q1_q3_range","proximity","proximity_label"):
        assert s[k] is None
    assert s["predicted_price"] == 100


def test_invalid_prices_ignored_not_zeroed():
    comps = [_c(1, 100), _c(2, None), _c(3, "abc"), _c(4, float("nan"))]
    s = stats.market_stats(comps, predicted_price=100)
    assert s["n"] == 1
    assert s["min"] == s["max"] == s["median"] == 100.0


def test_stats_only_on_selected_comparables():
    selected = [_c(1, 100), _c(2, 200)]
    pool_like_extra = _c(3, 9999)
    s = stats.market_stats(selected, predicted_price=150)
    assert s["n"] == 2 and s["max"] == 200.0
    assert pool_like_extra["price_clean"] == 9999   # non compté


def test_reliability_levels_and_dimensions():
    strong = {
        "comparables": [_c(i, 100, distance_m=50, similarity_structurelle=0.9, text_score=0.9) for i in range(10)],
        "n_returned": 10, "n_min": 5, "r_used_m": 250, "n_hosts": 5, "n_dropped_per_host": 0,
    }
    r = stats.reliability(strong, stats.market_stats(strong["comparables"]))
    assert r["level"] == "Élevée"
    for dim in ("nombre","geo","similarite"):
        assert dim in r["dimensions"]
    assert r["thresholds_status"].startswith("proposition documentée")

    weak = {"comparables": [_c(1, 100, distance_m=1500, similarity_structurelle=0.1, text_score=None)],
            "n_returned": 1, "n_min": 5, "r_used_m": 2000, "n_hosts": 1, "n_dropped_per_host": 0}
    r2 = stats.reliability(weak, stats.market_stats(weak["comparables"]))
    assert r2["level"] == "Faible"

    empty = {"comparables": [], "n_returned": 0, "n_min": 5, "r_used_m": 0, "n_hosts": 0, "n_dropped_per_host": 0}
    r3 = stats.reliability(empty, stats.market_stats([]))
    assert r3["level"] == "Faible"


def test_build_warnings_required():
    retrieval_result = {
        "comparables": [_c(1, 100, bathroom_count=None, name_clean=None)],
        "n_returned": 1, "n_min": 5, "n_max": 10, "r_used_m": 500, "expansion": True,
        "n_hosts": 1, "n_dropped_per_host": 3, "query_text_source": "description_clean",
    }
    w = stats.build_warnings(retrieval_result, stats.market_stats(retrieval_result["comparables"]), ["avertissement prédiction"])
    joined = " ".join(w)
    assert any("Moins de 5" in x for x in w)
    assert any("Expansion géographique" in x for x in w)
    assert any("Informations manquantes" in x for x in w)
    assert any("Doublons" in x or "doublons" in x for x in w)
    assert any("physical" in x.lower() or "physiques" in x.lower() for x in w)
    assert "avertissement prédiction" in w
    # Concentration déjà couverte par retrieval ou stats ; ne pas exiger.
    # pas de doublons
    assert len(w) == len(set(w))
