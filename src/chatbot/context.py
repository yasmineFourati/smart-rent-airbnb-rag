"""Contexte de prédiction + gestion de session pour SmartRent AI Assistant.

Le chatbot **lit** l'état de prédiction existant (``sr_prediction`` produit par
``app/pages/estimation.py``). Il ne relance jamais le modèle, ne modifie pas
``sr_prediction`` et ne touche pas aux données du prédicteur.

Aucune mémoire persistante entre sessions Streamlit. Changement de logement :
nouvelle prédiction détectée par signature ; confirmation requise pendant une
conversation ; refus = conservation intégrale du contexte + historique ; confirmation
= remise à zéro + nouveau contexte. Jamais de mélange entre deux logements.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, MutableMapping

from src import config

# --- clés de session (Streamlit st.session_state) ----------------------------
CHAT_HISTORY_KEY = "sr_chat_history"            # [{role, content, result?, lang?}]
CHAT_ACTIVE_PREDICTION_KEY = "sr_chat_active_prediction"   # snapshot privé du chatbot
CHAT_ACTIVE_SIGNATURE_KEY = "sr_chat_listing_signature"
CHAT_PENDING_NEW_PREDICTION_KEY = "sr_chat_pending_new_prediction"
CHAT_PENDING_NEW_SIGNATURE_KEY = "sr_chat_pending_new_signature"
CHAT_LAST_RESULT_KEY = "sr_chat_last_result"
CHAT_PENDING_RESET_KEY = "sr_chat_pending_reset"   # conservé pour compat, bool

PREDICTION_KEY = "sr_prediction"   # état produit par la page estimation

SESSION_KEYS = [
    CHAT_HISTORY_KEY,
    CHAT_ACTIVE_PREDICTION_KEY,
    CHAT_ACTIVE_SIGNATURE_KEY,
    CHAT_PENDING_NEW_PREDICTION_KEY,
    CHAT_PENDING_NEW_SIGNATURE_KEY,
    CHAT_LAST_RESULT_KEY,
    CHAT_PENDING_RESET_KEY,
]

LISTING_FIELDS = [
    "accommodates",
    "latitude",
    "longitude",
    "bedrooms",
    "beds",
    "bathroom_count",
    "minimum_nights",
    "maximum_nights",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
    "description",
]


def _num(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _num_or(value: Any, default: float) -> float:
    number = _num(value, None)
    return default if number is None else number


def _item_to_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, config.ListingInput):
        raw = {
            "accommodates": item.accommodates,
            "latitude": item.latitude,
            "longitude": item.longitude,
            "bedrooms": item.bedrooms,
            "beds": item.beds,
            "bathroom_count": item.bathroom_count,
            "minimum_nights": item.minimum_nights,
            "maximum_nights": item.maximum_nights,
            "neighbourhood_cleansed": item.neighbourhood_cleansed,
            "property_type": item.property_type,
            "room_type": item.room_type,
            "description": item.description,
        }
    elif isinstance(item, dict):
        raw = dict(item)
    else:
        raw = {}

    listing: dict[str, Any] = {}
    listing["accommodates"] = int(_num_or(raw.get("accommodates"), 1))
    listing["latitude"] = _num_or(raw.get("latitude"), 0.0)
    listing["longitude"] = _num_or(raw.get("longitude"), 0.0)
    listing["bedrooms"] = _num_or(raw.get("bedrooms"), 0.0)
    listing["beds"] = _num_or(raw.get("beds"), 1.0)
    bathroom = _num(raw.get("bathroom_count"), None)
    listing["bathroom_count"] = bathroom  # None = valeur absente, DISTINCT de zéro
    listing["minimum_nights"] = _num_or(raw.get("minimum_nights"), 1.0)
    listing["maximum_nights"] = _num_or(raw.get("maximum_nights"), 1.0)
    listing["neighbourhood_cleansed"] = _str(raw.get("neighbourhood_cleansed"))
    listing["property_type"] = _str(raw.get("property_type"))
    listing["room_type"] = _str(raw.get("room_type"))
    listing["description"] = _str(raw.get("description") or raw.get("description_clean"))
    return listing


def snapshot_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    """Copie **privée** de la dernière prédiction SmartRent pour le chatbot.

    On garde : caractéristiques du logement + localisation + quartier + prix
    prédit + autres informations disponibles. On n'invente rien (ex. pas de
    ``name_clean`` s'il n'est pas fourni). Lecture seule.
    """
    if not isinstance(prediction, dict):
        return {}

    item = _item_to_dict(prediction.get("item"))

    snap: dict[str, Any] = {
        "price": _num(prediction.get("price"), None),
        "item": item,
        "quartier_effectif": _str(
            prediction.get("quartier_effectif") or item.get("neighbourhood_cleansed")
        ),
        "quartier_saisi": _str(prediction.get("quartier_saisi")),
        "quartier_distance_km": _num(prediction.get("quartier_distance_km"), None),
        "notice": _str(prediction.get("notice")),
        "formatting": _str(prediction.get("formatting")),
        "tabular_dim": prediction.get("tabular_dim"),
        "svd_dim": prediction.get("svd_dim"),
        "total_dim": prediction.get("total_dim"),
        "tfidf_nonzero": prediction.get("tfidf_nonzero"),
        "description_length": prediction.get("description_length"),
        "description_empty": prediction.get("description_empty"),
        "warnings": list(prediction.get("warnings") or []),
        "quartier_stats": prediction.get("quartier_stats"),
        # champs optionnels si un jour ils sont transmis (jamais inventés) :
        "name_clean": _str(prediction.get("name_clean")),
        "description_clean": _str(prediction.get("description_clean")),
        "description_nlp": _str(prediction.get("description_nlp")),
        "id": _str(prediction.get("id")),
    }

    # coordonnées + quartier toujours dans item
    item["neighbourhood_cleansed"] = (
        snap["quartier_effectif"] or item.get("neighbourhood_cleansed") or ""
    )

    return snap


def listing_from_prediction(prediction: dict[str, Any]) -> config.ListingInput:
    """Reconstruit un ``ListingInput`` (lecture seule) pour le moteur de
    recherche des comparables, sans relancer le modèle."""
    if isinstance(prediction, config.ListingInput):
        return prediction
    snap = prediction if _looks_like_snapshot(prediction) else snapshot_prediction(prediction)
    item = _item_to_dict(snap.get("item") if isinstance(snap, dict) else {})

    bathroom = item.get("bathroom_count")
    return config.ListingInput(
        accommodates=int(_num_or(item.get("accommodates"), 1)),
        latitude=_num_or(item.get("latitude"), 0.0),
        longitude=_num_or(item.get("longitude"), 0.0),
        bedrooms=_num_or(item.get("bedrooms"), 0.0),
        beds=_num_or(item.get("beds"), 1.0),
        bathroom_count=None if bathroom is None else float(bathroom),
        minimum_nights=_num_or(item.get("minimum_nights"), 1.0),
        maximum_nights=_num_or(item.get("maximum_nights"), 1.0),
        neighbourhood_cleansed=str(
            (snap.get("quartier_effectif") if isinstance(snap, dict) else None)
            or item.get("neighbourhood_cleansed")
            or ""
        ),
        property_type=str(item.get("property_type") or ""),
        room_type=str(item.get("room_type") or ""),
        description=str(item.get("description") or ""),
    )


def _looks_like_snapshot(value: Any) -> bool:
    return isinstance(value, dict) and ("item" in value or "price" in value)


def listing_signature(snapshot: dict[str, Any]) -> str:
    """Signature stable du logement + prix prédit + contexte, pour détecter une
    **nouvelle prédiction** sans confondre une restauration de page.

    Tout changement de l'une des caractéristiques du logement, de la localisation,
    du quartier ou du prix prédit produit une nouvelle signature.
    """
    if not snapshot:
        return ""
    item = _item_to_dict(snapshot.get("item") if isinstance(snapshot, dict) else None)
    if isinstance(snapshot, dict) and snapshot.get("quartier_effectif"):
        item["neighbourhood_cleansed"] = snapshot["quartier_effectif"]

    payload = {
        "item": {k: item.get(k) for k in LISTING_FIELDS},
        "price": _num(snapshot.get("price") if isinstance(snapshot, dict) else None, None),
        "quartier_effectif": _str(snapshot.get("quartier_effectif") if isinstance(snapshot, dict) else ""),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def prediction_signature(prediction: dict[str, Any]) -> str:
    return listing_signature(snapshot_prediction(prediction))


def prediction_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Résumé exposé à l'UI + au LLM. Toutes les informations sont issues de
    ``sr_prediction`` ; ``name_clean`` n'est pas inventé."""
    item = _item_to_dict(snapshot.get("item") or {})
    return {
        "prix_predit": snapshot.get("price"),
        "prix_predit_formatte": snapshot.get("formatting"),
        "nature_prix": "prix prédit SmartRent (D200__HGB) ; pas prix réservé ; pas prix réel du propriétaire",
        "caracteristiques": item,
        "name_clean": snapshot.get("name_clean") or None,   # non transmis par l'app si vide
        "description_clean_disponible": bool((item.get("description") or "").strip()),
        "localisation": {
            "latitude": item.get("latitude"),
            "longitude": item.get("longitude"),
            "quartier": snapshot.get("quartier_effectif") or item.get("neighbourhood_cleansed"),
            "quartier_saisi": snapshot.get("quartier_saisi"),
        },
        "quartier": snapshot.get("quartier_effectif") or item.get("neighbourhood_cleansed"),
        "quartier_stats": snapshot.get("quartier_stats"),
        "modele": "D200__HGB",
        "fusion": "Early Fusion",
        "caracteristiques_modele": "74 tabulaires + 200 composantes SVD = 274",
        "dimensions": {
            "tabular": snapshot.get("tabular_dim"),
            "svd": snapshot.get("svd_dim"),
            "total": snapshot.get("total_dim"),
        },
        "avertissements_prediction": snapshot.get("warnings") or [],
        "description_empty": snapshot.get("description_empty"),
    }


# --- session ------------------------------------------------------------------

def init_chat_session(session: MutableMapping[str, Any]) -> None:
    """Initialise les clés du chatbot sans rien effacer. Session-only."""
    session.setdefault(CHAT_HISTORY_KEY, [])
    session.setdefault(CHAT_ACTIVE_PREDICTION_KEY, None)
    session.setdefault(CHAT_ACTIVE_SIGNATURE_KEY, None)
    session.setdefault(CHAT_PENDING_NEW_PREDICTION_KEY, None)
    session.setdefault(CHAT_PENDING_NEW_SIGNATURE_KEY, None)
    session.setdefault(CHAT_LAST_RESULT_KEY, None)
    session.setdefault(CHAT_PENDING_RESET_KEY, False)


def clear_chat(
    session: MutableMapping[str, Any],
    active_prediction: dict[str, Any] | None = None,
    active_signature: str | None = None,
) -> None:
    """Efface **uniquement** la mémoire du chatbot. Ne touche pas
    ``sr_prediction``, ni aucun artefact, ni aucune prédiction."""
    session[CHAT_HISTORY_KEY] = []
    session[CHAT_ACTIVE_PREDICTION_KEY] = active_prediction
    session[CHAT_ACTIVE_SIGNATURE_KEY] = active_signature
    session[CHAT_PENDING_NEW_PREDICTION_KEY] = None
    session[CHAT_PENDING_NEW_SIGNATURE_KEY] = None
    session[CHAT_LAST_RESULT_KEY] = None
    session[CHAT_PENDING_RESET_KEY] = False


def start_new_listing(
    session: MutableMapping[str, Any],
    snapshot: dict[str, Any],
    signature: str,
) -> None:
    """Confirmation : ancien historique effacé ; nouveau contexte + nouvelle
    conversation, sans mélange avec l'ancien logement."""
    clear_chat(session, active_prediction=snapshot, active_signature=signature)


def refuse_new_listing(session: MutableMapping[str, Any]) -> None:
    """Refus : contexte + conversation **anciens** conservés intégralement ;
    proposition en attente simplement annulée. Le nouveau ``sr_prediction``
    n'est pas lu tant qu'une confirmation n'a pas été donnée."""
    session[CHAT_PENDING_NEW_PREDICTION_KEY] = None
    session[CHAT_PENDING_NEW_SIGNATURE_KEY] = None


def set_pending_new_listing(
    session: MutableMapping[str, Any],
    snapshot: dict[str, Any],
    signature: str,
) -> None:
    session[CHAT_PENDING_NEW_PREDICTION_KEY] = snapshot
    session[CHAT_PENDING_NEW_SIGNATURE_KEY] = signature
