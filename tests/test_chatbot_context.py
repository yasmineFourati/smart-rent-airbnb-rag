"""Contexte + session SmartRent AI Assistant (lecture seule du prédicteur)."""

from __future__ import annotations

import pytest

from src import config
from src.chatbot import context


def _prediction(**overrides):
    item = dict(config.TEST_ENTRY)
    item.update(overrides.pop("item", {}))
    base = {
        "price": 264.4043431317544,
        "item": item,
        "quartier_effectif": "Popincourt",
        "quartier_saisi": "Popincourt",
        "quartier_distance_km": 0.2,
        "notice": None,
        "formatting": "264,40 €",
        "tabular_dim": 74,
        "svd_dim": 200,
        "total_dim": 274,
        "tfidf_nonzero": 20,
        "description_length": 140,
        "description_empty": False,
        "warnings": [],
        "quartier_stats": None,
    }
    base.update(overrides)
    return base


def test_snapshot_reads_real_sr_prediction_fields():
    pred = _prediction()
    snap = context.snapshot_prediction(pred)
    item = snap["item"]
    assert snap["price"] == pytest.approx(264.4043431317544)
    assert snap["quartier_effectif"] == "Popincourt"
    assert snap["total_dim"] == 274
    assert item["accommodates"] == 4
    assert item["latitude"] == pytest.approx(48.86159)
    assert item["longitude"] == pytest.approx(2.37952)
    assert item["room_type"] == "Entire home/apt"
    assert item["property_type"] == "Entire rental unit"
    assert item["description"].startswith("You will spend a pleasant stay")
    assert item["bathroom_count"] == 1.0
    # rien inventé :
    assert snap["name_clean"] == ""
    assert "shap" not in snap
    assert "reviews" not in item and "host_about" not in item


def test_snapshot_does_not_invent_missing():
    snap = context.snapshot_prediction({"price": 100, "item": {}})
    assert snap["name_clean"] == ""
    assert snap["item"]["bathroom_count"] is None
    assert snap["item"]["description"] == ""
    assert snap["price"] == 100
    assert snap["total_dim"] is None


def test_bedrooms_zero_and_beds_zero_preserved():
    snap = context.snapshot_prediction(_prediction(item={"bedrooms": 0.0, "beds": 0.0}))
    assert snap["item"]["bedrooms"] == 0.0
    assert snap["item"]["beds"] == 0.0
    listing = context.listing_from_prediction(snap)
    assert listing.bedrooms == 0.0
    assert listing.beds == 0.0


def test_bathroom_missing_distinct_from_zero():
    snap_missing = context.snapshot_prediction(_prediction(item={"bathroom_count": None}))
    snap_zero = context.snapshot_prediction(_prediction(item={"bathroom_count": 0.0}))
    assert snap_missing["item"]["bathroom_count"] is None
    assert snap_zero["item"]["bathroom_count"] == 0.0
    assert context.listing_from_prediction(snap_missing).bathroom_count is None
    assert context.listing_from_prediction(snap_zero).bathroom_count == 0.0


def test_listing_from_prediction_is_listing_input():
    listing = context.listing_from_prediction(_prediction())
    assert isinstance(listing, config.ListingInput)
    assert listing.neighbourhood_cleansed == "Popincourt"


def test_signature_stable_and_sensitive():
    snap1 = context.snapshot_prediction(_prediction())
    snap2 = context.snapshot_prediction(_prediction())
    assert context.listing_signature(snap1) == context.listing_signature(snap2)
    assert context.listing_signature(snap1) != context.listing_signature(
        context.snapshot_prediction(_prediction(price=999.0))
    )
    assert context.listing_signature(snap1) != context.listing_signature(
        context.snapshot_prediction(_prediction(item={"beds": 4.0}))
    )
    assert context.listing_signature(snap1) != context.listing_signature(
        context.snapshot_prediction(_prediction(item={"latitude": 48.9}))
    )
    assert context.listing_signature(snap1) != context.listing_signature(
        context.snapshot_prediction(_prediction(quartier_effectif="Louvre"))
    )


def test_prediction_summary_marks_price_nature_and_missing_name():
    summary = context.prediction_summary(context.snapshot_prediction(_prediction()))
    assert summary["prix_predit"] == pytest.approx(264.4043431317544)
    assert summary["name_clean"] is None       # non transmis, pas inventé
    assert summary["modele"] == "D200__HGB"
    assert "prix prédit" in summary["nature_prix"].lower() or "price" in summary["nature_prix"].lower()
    assert "prix réservé" in summary["nature_prix"] or "reserved" in summary["nature_prix"].lower() or "prix réservé" in summary["nature_prix"]


def test_session_start_refuse_confirm_cycle():
    session: dict = {}
    context.init_chat_session(session)

    snap1 = context.snapshot_prediction(_prediction())
    sig1 = context.listing_signature(snap1)
    context.start_new_listing(session, snap1, sig1)
    session[context.CHAT_HISTORY_KEY] = [
        {"role": "user", "content": "prix ?"},
        {"role": "assistant", "content": "..."},
    ]
    session[context.CHAT_LAST_RESULT_KEY] = {"x": 1}

    snap2 = context.snapshot_prediction(_prediction(price=500.0))
    sig2 = context.listing_signature(snap2)
    assert sig2 != sig1

    # proposition en attente (nouvelle prédiction détectée)
    context.set_pending_new_listing(session, snap2, sig2)
    # refus : contexte + conversation anciens intacts ; proposition annulée
    context.refuse_new_listing(session)
    assert session[context.CHAT_ACTIVE_PREDICTION_KEY] == snap1
    assert session[context.CHAT_ACTIVE_SIGNATURE_KEY] == sig1
    assert len(session[context.CHAT_HISTORY_KEY]) == 2
    assert session[context.CHAT_LAST_RESULT_KEY] == {"x": 1}
    assert session[context.CHAT_PENDING_NEW_PREDICTION_KEY] is None
    # jamais mélangé :
    assert session[context.CHAT_ACTIVE_PREDICTION_KEY] != snap2

    # re-propose + confirmation
    context.set_pending_new_listing(session, snap2, sig2)
    pending = session[context.CHAT_PENDING_NEW_PREDICTION_KEY]
    pending_sig = session[context.CHAT_PENDING_NEW_SIGNATURE_KEY]
    context.start_new_listing(session, pending, pending_sig)
    assert session[context.CHAT_ACTIVE_PREDICTION_KEY] == snap2
    assert session[context.CHAT_ACTIVE_SIGNATURE_KEY] == sig2
    assert session[context.CHAT_HISTORY_KEY] == []     # ancien historique effacé
    assert session[context.CHAT_LAST_RESULT_KEY] is None
    assert session[context.CHAT_PENDING_NEW_PREDICTION_KEY] is None


def test_clear_chat_does_not_touch_prediction():
    session = {context.PREDICTION_KEY: _prediction(), context.CHAT_HISTORY_KEY: [1]}
    before = session[context.PREDICTION_KEY].copy()
    context.clear_chat(session, active_prediction=None, active_signature=None)
    assert session[context.PREDICTION_KEY] == before
    assert session[context.CHAT_HISTORY_KEY] == []
