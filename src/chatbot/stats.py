"""Statistiques de marché + fiabilité + proximité + avertissements.

Calculs **uniquement** sur les annonces comparables **effectivement
sélectionnées**. Jamais sur le pool élargi, jamais inventés.

- `price_clean` = prix affiché ; pas prix réservé ; `price_pred` SmartRent =
  estimation modèle, distinct du prix affiché observé.
- `price_clean` **n'a jamais servi au score de similarité** ; il sert ici à
  décrire la distribution des prix des comparables retenus.

Affichage : médiane + plage descriptive Q1–Q3 ; **jamais** présentée comme
intervalle de prédiction du modèle. Aucune causalité.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

from .retrieval import N_MIN, N_MAX, RADIUS_SCHEDULE_M, RADIUS_MAX_M


def _prices(comparables: list[dict[str, Any]]) -> list[float]:
    out = []
    for c in comparables:
        value = c.get("price_clean", c.get("prix_par_nuit"))
        try:
            number = float(value)   # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def percentile(sorted_values: list[float], p: float) -> float | None:
    """Quantile par interpolation linéaire sur les valeurs **triées**, type
    inclusif (position `(n-1)*p`). Q1=`p=.25`, Q3=`p=.75`. `None` si vide."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * p
    lo = math.floor(pos); hi = math.ceil(pos); frac = pos - lo
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def market_stats(
    comparables: list[dict[str, Any]],
    predicted_price: float | None = None,
) -> dict[str, Any]:
    """Statistiques descriptives sur les `comparables` sélectionnés + proximité
    du prix prédit. `n=0` → `None`, jamais `0` inventé."""
    values = sorted(_prices(comparables))
    n = len(values)

    try:
        predicted = float(predicted_price) if predicted_price is not None else None
        if predicted is not None and not math.isfinite(predicted):
            predicted = None
    except (TypeError, ValueError):
        predicted = None

    if n == 0:
        return {
            "n": 0,
            "median": None, "q1": None, "q3": None, "iqr": None,
            "min": None, "max": None,
            "q1_q3_range": None,
            "predicted_price": predicted,
            "proximity": None,           # inférieur / proche / supérieur
            "proximity_label": None,
            "proximity_detail": "Aucun comparable vérifié.",
            "proximity_thresholds": None,
            "scope": "comparables sélectionnés uniquement ; pas intervalle de prédiction",
            "n_required": N_MIN, "n_max": N_MAX,
        }

    med = float(median(values))
    q1 = percentile(values, 0.25); q3 = percentile(values, 0.75)
    iqr = (q3 - q1) if (q1 is not None and q3 is not None) else None
    vmin = float(values[0]); vmax = float(values[-1])

    proximity = None; proximity_label = None
    if predicted is not None and q1 is not None and q3 is not None:
        if predicted < q1:
            proximity = "inférieur"; proximity_label = "inférieur au marché"
        elif predicted > q3:
            proximity = "supérieur"; proximity_label = "supérieur au marché"
        else:
            proximity = "proche"; proximity_label = "proche du marché"

    return {
        "n": n,
        "median": round(med, 2),
        "q1": round(q1, 2) if q1 is not None else None,
        "q3": round(q3, 2) if q3 is not None else None,
        "iqr": round(iqr, 2) if iqr is not None else None,
        "min": round(vmin, 2),
        "max": round(vmax, 2),
        "q1_q3_range": (
            {"low": round(q1, 2), "high": round(q3, 2)} if q1 is not None and q3 is not None else None
        ),
        "predicted_price": round(predicted, 2) if predicted is not None else None,
        "proximity": proximity,
        "proximity_label": proximity_label,
        "proximity_detail": (
            None if proximity is None else
            f"prix prédit {proximity_label} : seuils définis explicitement par Q1/Q3 "
            "(inférieur si prix < Q1 ; proche si Q1 ≤ prix ≤ Q3 ; supérieur si prix > Q3). "
            "Seuils proposés pour validation ; pas causalité ; pas intervalle de prédiction."
        ),
        "proximity_thresholds": (
            None if q1 is None or q3 is None else {"q1": round(q1, 2), "q3": round(q3, 2)}
        ),
        "scope": "comparables sélectionnés uniquement ; pas intervalle de prédiction",
        "n_required": N_MIN, "n_max": N_MAX,
    }


# --- Fiabilité ----------------------------------------------------------------
RELIABILITY_LEVELS = ("Faible", "Moyenne", "Élevée")

# Proposition documentée pour validation ; NE PAS présenter comme validée.
QUALITY_THRESHOLDS = {"elevee": 0.75, "moyenne": 0.40}


def reliability(
    retrieval_result: dict[str, Any],
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Indicateur qualitatif `Faible/Moyenne/Élevée` à partir de trois
    dimensions : nombre, proximité géographique, similarité
    structurelle + textuelle. **Seuils proposés, à valider** ; pas une
    probabilité inventée ; pas liée à la confiance du modèle D200.

    n_quality        = min(1, n_returned / n_min)
    geo_quality      = clamp(1 - mean_distance_m / radius_used_or_250m, 0, 1)
    similarity       = moyenne des composantes disponibles
                       (`similarity_structurelle`, `text_score`, matchs...)
    overall          = moyenne des dimensions disponibles
    Élevée si overall ≥ 0.75 ; Moyenne si ≥ 0.40 ; sinon Faible.
    """
    comps = retrieval_result.get("comparables") or []
    n_returned = len(comps)
    n_min = int(retrieval_result.get("n_min") or N_MIN)

    n_quality = _clamp(min(1.0, n_returned / n_min)) if n_min else 0.0

    distances = [c.get("distance_m") for c in comps if isinstance(c.get("distance_m"), (int, float))]
    mean_distance = sum(distances) / len(distances) if distances else None
    r_used = retrieval_result.get("r_used_m") or 0
    if mean_distance is None:
        geo_quality = None
    else:
        denominator = float(r_used) if r_used and r_used > 0 else float(RADIUS_SCHEDULE_M[0])
        geo_quality = _clamp(1.0 - mean_distance / denominator)

    sim_parts: list[float] = []
    for c in comps:
        for key in ("similarity_structurelle", "text_score"):
            value = c.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                sim_parts.append(_clamp(float(value)))
    similarity_quality = (sum(sim_parts) / len(sim_parts)) if sim_parts else None

    dimensions = {"nombre": n_quality, "geo": geo_quality, "similarite": similarity_quality}
    available = [v for v in dimensions.values() if v is not None]
    overall = sum(available) / len(available) if available else 0.0

    if overall >= QUALITY_THRESHOLDS["elevee"]:
        level = "Élevée"
    elif overall >= QUALITY_THRESHOLDS["moyenne"]:
        level = "Moyenne"
    else:
        level = "Faible"

    return {
        "level": level,
        "dimensions": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dimensions.items()},
        "overall": round(overall, 3),
        "n_returned": n_returned,
        "n_min": n_min,
        "r_used_m": r_used,
        "mean_distance_m": round(mean_distance, 1) if mean_distance is not None else None,
        "thresholds": QUALITY_THRESHOLDS,
        "thresholds_status": "proposition documentée pour validation, non validée scientifiquement",
    }


# --- Avertissements ------------------------------------------------------------
def build_warnings(
    retrieval_result: dict[str, Any],
    stats: dict[str, Any],
    prediction_warnings: list[str] | None = None,
) -> list[str]:
    """Avertissements contextuels obligatoires, sans inventer."""
    warnings: list[str] = list(retrieval_result.get("warnings") or [])

    n_returned = retrieval_result.get("n_returned", len(retrieval_result.get("comparables") or []))
    n_min = retrieval_result.get("n_min", N_MIN)
    if n_returned < n_min:
        msg = f"Moins de {n_min} comparables."
        if msg not in warnings and not any("Moins de" in w for w in warnings):
            warnings.append(msg)
    if retrieval_result.get("expansion") or (retrieval_result.get("r_used_m") or 0) > 0:
        msg = "Expansion géographique."
        if msg not in warnings:
            warnings.append(msg)
    # informations manquantes
    comps = retrieval_result.get("comparables") or []
    missing_fields = []
    checks = {
        "bathroom_count": "Salles de bain",
        "name_clean": "Titre",
        "accommodates": "Capacité",
        "bedrooms": "Chambres",
        "beds": "Lits",
    }
    for field, label in checks.items():
        if any(c.get(field) is None for c in comps):
            missing_fields.append(label)
    if missing_fields:
        warnings.append("Informations manquantes : " + ", ".join(sorted(set(missing_fields))) + ".")
    if retrieval_result.get("query_text_source") == "none":
        warnings.append("Requête sans texte exploitable ; scoring descriptif non utilisé.")

    warnings.append("Diversité limitée possible ; voir composition affichée." if comps else "Aucune information suffisante.")
    # pas de `Diversité limitée` si déjà mis ; simple
    if comps:
        warnings = [w for w in warnings if w != "Diversité limitée possible ; voir composition affichée."]
    warnings.append(
        "Aucune détection supplémentaire de doublons physiques ; absence de clé logement physique."
    )

    # concentration hôte
    n_hosts = retrieval_result.get("n_hosts") or 0
    if n_returned and n_hosts:
        if n_returned - retrieval_result.get("n_dropped_per_host", 0) >= 0 and (n_returned / n_hosts) >= 1.5:
            msg = "Concentration des annonces chez certains hôtes."
            if msg not in warnings and not any("Concentration chez certains hôtes" in w for w in warnings):
                warnings.append(msg)

    # avertissements du modèle prédictif (honnête, sans inventer)
    for w in prediction_warnings or []:
        if w and w not in warnings:
            warnings.append(str(w))

    # dé-doublonner
    seen = set(); out = []
    for w in warnings:
        if w not in seen:
            seen.add(w); out.append(w)
    return out
