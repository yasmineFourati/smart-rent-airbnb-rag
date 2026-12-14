"""Moteur de recherche des annonces Airbnb comparables (SmartRent).

Approche hybride validée :
1. Filtres préliminaires (hard) : Paris intra-muros, coords valides, prix
   exploitable, `room_type` **strictement identique**.
2. Priorité stricte au même quartier. Si < `n_min`, élargissement
   géographique **progressif** (Haversine) `250 m → 500 m → 1 km → 1,5 km
   → 2 km`. `r_max = 2 km`. Ne jamais relâcher `room_type`. Ne jamais
   relâcher les autres filtres pour atteindre artificiellement `n_min`.
3. Classement multicritère des candidats retenus (`price_clean` JAMAIS dans
   le score de similarité) : proximité géographique, `accommodates`,
   `property_type`, `bedrooms`, `beds`, `bathroom_count`, même quartier,
   similarité textuelle **titre + description**.
4. Résultat : `n_min=5`, `n_max=10`, max **2** annonces par `host_id`.
   Si < `n_min` après `r_max`, renvoyer ce qui existe + avertissement.

**Données** : `notebooks/data/processed/smartrent_eligible_with_description_nlp_v2.csv`
(lecture seule, cache mémoire). `id` unique. `price_clean` = prix affiché,
**pas** prix réservé. Aucune détection supplémentaire de doublons physiques
(absence de clé logement physique ; doublons `name/lat/lon` connus).

**Scoring (proposé, documenté, à valider scientifiquement ; pas inventé
comme décision déjà validée)** :

```
sim_attr(x,y)      = 1 / (1 + |x - y|)            (attributs disponibles)
s_accommodates     = sim_attr(accommodates, a*)
s_property         = 1 si property_type identique sinon 0
s_bedrooms         = sim_attr(bedrooms, b*)
s_beds             = sim_attr(beds, bed*)
s_bathroom         = sim_attr(bathroom_count, bath*) si présent des deux côtés
                     sinon `None` ; `bathroom_count` absent DISTINCT de zéro ;
                     `bedrooms = 0` valide (studio) ; `beds=0` : pas exclu,
                     simplement la similarité numérique vaut 0 si l'autre >0.
s_quartier         = 1 si même quartier sinon 0
s_geo              = 1 / (1 + d_geo / 500 m)
s_text             = cosinus TF-IDF( titre + description_candidate,
                                       titre + description_requête )
                     candidate `description_nlp` si non vide sinon
                     `description_clean` sinon aucune `s_text` ;
                     requête : `description_clean` (+ titre si disponible ;
                     **`name_clean` n'est pas transmis par le formulaire
                     SmartRent actuel**) ;
                     `description_nlp` requête utilisée si fourni ; si les
                     deux descriptions sont indisponibles, l'annonce est
                     gardée sans `s_text`.
score              = Σ w_k s_k / Σ w_k  (composantes `None` exclues et
                     poids renormalisés ; **price_clean exclu**)

WEIGHTS (proposition documentée pour validation) :
  geo=0.30 accommodates=0.15 text=0.20 property_type=0.10 bedrooms=0.10
  beds=0.05 bathroom_count=0.05 quartier_match=0.05

minimum_nights / maximum_nights : NON utilisés au classement.
```
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src import config

# --- paramètres VALIDÉS par la mission ---------------------------------------
N_MIN = 5                    # minimum souhaité
N_MAX = 10                   # maximum retourné
MAX_PER_HOST = 2             # max annonces par host_id dans les résultats
ROOM_TYPE_STRICT = True      # filtre strict, jamais relâché
SAME_QUARTIER_FIRST = True
RADIUS_SCHEDULE_M: tuple[int, ...] = (250, 500, 1000, 1500, 2000)
RADIUS_MAX_M = 2000
HAVERSINE_RADIUS_M = 6371_000.0   # rayon terrestre ~6371 km

# --- paramètres PROPOSÉS / À VALIDER (jamais présentés comme déjà validés) --
WEIGHTS: dict[str, float] = {
    "geo": 0.30,
    "accommodates": 0.15,
    "text": 0.20,
    "property_type": 0.10,
    "bedrooms": 0.10,
    "beds": 0.05,
    "bathroom_count": 0.05,
    "quartier_match": 0.05,
}
GEO_SCALE_M = 500.0           # échelle d'atténuation de la distance
BATHROOM_MISSING_POLICY = "accept_neutral_renorm"   # pas rejeter ; pas zéro
NAME_CLEAN_QUERY_POLICY = (
    "app_streamlit_currently_does_not_transmit_name_clean ; query title only "
    "if present ; candidate title always used"
)
DESCRIPTION_FALLBACK = "description_nlp_if_nonempty_else_description_clean_else_none"

DATASET_PATH = (
    config.ROOT / "notebooks" / "data" / "processed"
    / "smartrent_eligible_with_description_nlp_v2.csv"
)

TEXT_COLUMNS = ["name_clean", "description_clean", "description_nlp"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _num_or(value: Any, default: float) -> float:
    number = _num(value, None)
    return default if number is None else number


def _num(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _none_if_missing(value: Any) -> float | None:
    return _num(value, None)


# --- Géographie ---------------------------------------------------------------

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance géodésique Haversine en mètres ; `R = 6371 km`. Renvoie `inf`
    si une coordonnée n'est pas finie."""
    try:
        phi1 = math.radians(float(lat1)); phi2 = math.radians(float(lat2))
        dphi = math.radians(float(lat2) - float(lat1))
        dlambda = math.radians(float(lon2) - float(lon1))
    except (TypeError, ValueError):
        return float("inf")
    if not all(map(math.isfinite, [phi1, phi2, dphi, dlambda])):
        return float("inf")
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    a = min(1.0, max(0.0, a))
    return 2 * HAVERSINE_RADIUS_M * math.asin(math.sqrt(a))


def _point_in_ring(x: float, y: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_polygon(x: float, y: float, poly: list[list[list[float]]]) -> bool:
    if not poly or not _point_in_ring(x, y, poly[0]):
        return False
    for hole in poly[1:]:
        if _point_in_ring(x, y, hole):
            return False
    return True


@lru_cache(maxsize=1)
def _paris_features() -> tuple[dict[str, Any], ...]:
    """Frontières officielles embarquées `app/assets/paris_arrondissements.geojson`
    (Open Data Paris). Lecture seule ; pas de réseau."""
    path = config.PATH_GEOJSON
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return tuple(data.get("features") or [])
    except Exception:
        return ()


def in_paris(latitude: float, longitude: float) -> bool:
    """Point-in-polygon contre les 20 arrondissements parisiens. `True` si
    dans Paris intra-muros. Si le GeoJSON n'était pas lisible, on retombe sur
    les bornes d'observation SmartRent (documenté) — mais il est vérifié
    présent."""
    try:
        lat = float(latitude); lon = float(longitude)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    features = _paris_features()
    if features:
        return any(
            _point_in_polygon(lon, lat, (f.get("geometry") or {}).get("coordinates") or [])
            for f in features
        )
    return (
        config.LAT_MIN <= lat <= config.LAT_MAX
        and config.LON_MIN <= lon <= config.LON_MAX
    )


def quartier_of(latitude: float, longitude: float) -> str | None:
    """Quartier arrondissement contenant le point (`l_aroff`), `None` si hors
    Paris. Vérification additionnelle ; le matching prioritaire reste la
    `neighbourhood_cleansed` transmise."""
    try:
        lat = float(latitude); lon = float(longitude)
    except (TypeError, ValueError):
        return None
    for f in _paris_features():
        props = f.get("properties") or {}
        if _point_in_polygon(lon, lat, (f.get("geometry") or {}).get("coordinates") or []):
            return props.get("l_aroff")
    return None


# --- Dataset ------------------------------------------------------------------

def _empty_to_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def load_listings() -> list[dict[str, Any]]:
    """Charge le dataset **éligible** en lecture seule. 40 326 annonces.
    Aucune modification disque. Ne confond pas avec `smartrent_eligible_final`.
    """
    frame = pd.read_csv(DATASET_PATH, dtype={"id": "string"}, low_memory=False)
    records: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        rec: dict[str, Any] = {}
        for key, value in row.items():
            rec[key] = _empty_to_none(value)
        # normalisation numérique légère (en mémoire uniquement)
        for numeric in (
            "accommodates", "latitude", "longitude", "bedrooms", "beds",
            "bathroom_count", "minimum_nights", "maximum_nights", "price_clean",
        ):
            rec[numeric] = _none_if_missing(rec.get(numeric))
        rec["id"] = _str(rec.get("id"))
        rec["host_id"] = _str(rec.get("host_id")) or None
        for text_col in (
            "neighbourhood_cleansed", "property_type", "room_type",
            "name_clean", "description_clean", "description_nlp",
        ):
            rec[text_col] = _str(rec.get(text_col))
        records.append(rec)
    return records


# --- Candidat -----------------------------------------------------------------

def _candidate_description(candidate: dict[str, Any]) -> tuple[str, str]:
    """Retourne (texte_description, source). `description_nlp` si non vide
    sinon `description_clean` sinon `""`. Jamais d'invention."""
    description_nlp = _str(candidate.get("description_nlp"))
    if description_nlp:
        return description_nlp, "description_nlp"
    description_clean = _str(candidate.get("description_clean"))
    if description_clean:
        return description_clean, "description_clean"
    return "", "none"


def _candidate_text(candidate: dict[str, Any]) -> tuple[str, str]:
    title = _str(candidate.get("name_clean"))
    description, source = _candidate_description(candidate)
    full = "\n".join(part for part in (title, description) if part).strip()
    return full, source


def _query_text(
    listing: config.ListingInput,
    query_title: str = "",
    query_description_clean: str | None = None,
    query_description_nlp: str | None = None,
) -> tuple[str, str]:
    """Texte requête `titre + description`. `name_clean` (titre) **uniquement
    si transmis** (app SmartRent actuelle ne le transmet pas). Description
    requête = `description_nlp` si fourni sinon `description_clean` /
    `listing.description`. Fallback vérifié ; si les deux sont vides, pas de
    `s_text`."""
    title = _str(query_title)
    description_nlp = _str(query_description_nlp)
    description_clean = _str(query_description_clean if query_description_clean is not None else listing.description)
    if description_nlp:
        description, source = description_nlp, "description_nlp"
    elif description_clean:
        description, source = description_clean, "description_clean"
    else:
        description, source = "", "none"
    full = "\n".join(part for part in (title, description) if part).strip()
    return full, source


def _text_scores(query_text: str, candidate_texts: list[str]) -> list[float | None]:
    """Similarité textuelle TF-IDF + cosinus par requête (scikit-learn,
    **aucun artefact persisté**, **aucun embedding**, `price` non utilisé).
    `None` quand la requête ou le candidat n'a pas de texte."""
    results: list[float | None] = [None] * len(candidate_texts)
    if not query_text.strip() or not candidate_texts:
        return results
    # candidats avec texte uniquement
    indexed = [(i, t) for i, t in enumerate(candidate_texts) if t.strip()]
    if not indexed:
        return results
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception:
        return results
    texts = [query_text] + [t for _, t in indexed]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return results
    query_vector = matrix[0]
    # cosinus = produit scalaire puisque norm='l2'
    sims = (matrix[1:] @ query_vector.T).toarray().ravel()
    for (original_index, _), value in zip(indexed, sims):
        results[original_index] = float(max(0.0, min(1.0, value)))
    return results


def _sim_attr(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return 1.0 / (1.0 + abs(float(a) - float(b)))


def _score_components(candidate: dict[str, Any], query: config.ListingInput,
                      *, query_quartier: str, query_title: str,
                      query_description_clean: str, query_description_nlp: str) -> dict[str, float | None]:
    """Composantes de similarité disponibles pour un candidat. **Prix non
    inclus.** Valeurs `None` = composante indisponible (poids renormalisés)."""
    query_bathroom = _num(query.bathroom_count, None)
    candidate_bathroom = _num(candidate.get("bathroom_count"), None)

    candidate_lat = _num(candidate.get("latitude"), None)
    candidate_lon = _num(candidate.get("longitude"), None)
    if candidate_lat is None or candidate_lon is None:
        distance_m = float("inf")
    else:
        distance_m = haversine_m(query.latitude, query.longitude, candidate_lat, candidate_lon)
    s_geo = 1.0 / (1.0 + distance_m / GEO_SCALE_M) if math.isfinite(distance_m) else None

    property_type = _str(query.property_type)
    s_property = (
        1.0 if (property_type and _str(candidate.get("property_type")) == property_type) else
        (0.0 if property_type else None)
    )

    s_quartier = (
        1.0 if (query_quartier and _str(candidate.get("neighbourhood_cleansed")) == query_quartier) else
        (0.0 if query_quartier else None)
    )

    return {
        "geo": s_geo,
        "accommodates": _sim_attr(_num(query.accommodates), _num(candidate.get("accommodates"))),
        "property_type": s_property,
        "bedrooms": _sim_attr(_num(query.bedrooms), _num(candidate.get("bedrooms"))),
        "beds": _sim_attr(_num(query.beds), _num(candidate.get("beds"))),
        "bathroom_count": _sim_attr(query_bathroom, candidate_bathroom),   # None si l'un manque ; zéro ≠ manquant
        "quartier_match": s_quartier,
        # `text` ajouté séparément
    }


def _weighted_score(components: dict[str, float | None]) -> tuple[float | None, dict[str, float]]:
    available = {k: v for k, v in components.items() if v is not None and k in WEIGHTS}
    total_weight = sum(WEIGHTS[k] for k in available)
    if not available or total_weight <= 0:
        return None, {}
    contributions = {k: round(WEIGHTS[k] * float(v), 6) for k, v in available.items()}
    score = sum(WEIGHTS[k] * float(v) for k, v in available.items()) / total_weight
    return round(float(score), 6), contributions


# --- Recherche -----------------------------------------------------------------

def find_comparables(
    listing: config.ListingInput | dict[str, Any],
    listings: list[dict[str, Any]] | None = None,
    *,
    query_title: str = "",
    query_description_clean: str | None = None,
    query_description_nlp: str = "",
    current_id: str | None = None,
    n_min: int = N_MIN,
    n_max: int = N_MAX,
    max_per_host: int = MAX_PER_HOST,
    radius_schedule_m: Iterable[int] = RADIUS_SCHEDULE_M,
    r_max_m: int = RADIUS_MAX_M,
) -> dict[str, Any]:
    """Recherche des comparables pour un logement.

    Returns dict avec `comparables`, `n_returned`, `n_pool`, `n_min`, `n_max`,
    `r_used_m`, `expansion`, `n_same_quartier`, `n_neighboring_quartier`,
    `n_dropped_per_host`, `n_dropped_n_max`, `n_hosts`, `warnings`,
    `reason`, `score_components`, `room_type`, `query`, etc.
    """
    if isinstance(listing, config.ListingInput):
        query = listing
    else:
        query = config.ListingInput(
            accommodates=int(_num_or(listing.get("accommodates"), 1)),
            latitude=_num_or(listing.get("latitude"), 0.0),
            longitude=_num_or(listing.get("longitude"), 0.0),
            bedrooms=_num_or(listing.get("bedrooms"), 0.0),
            beds=_num_or(listing.get("beds"), 1.0),
            bathroom_count=_num(listing.get("bathroom_count"), None),
            minimum_nights=_num_or(listing.get("minimum_nights"), 1.0),
            maximum_nights=_num_or(listing.get("maximum_nights"), 1.0),
            neighbourhood_cleansed=_str(listing.get("neighbourhood_cleansed")),
            property_type=_str(listing.get("property_type")),
            room_type=_str(listing.get("room_type")),
            description=_str(listing.get("description")),
        )

    warnings: list[str] = []
    query_quartier = _str(query.neighbourhood_cleansed)
    room_type = _str(query.room_type)

    empty_result = {
        "comparables": [],
        "n_returned": 0,
        "n_pool": 0,
        "n_min": n_min,
        "n_max": n_max,
        "r_used_m": 0,
        "r_max_m": r_max_m,
        "expansion": False,
        "n_same_quartier": 0,
        "n_neighboring_quartier": 0,
        "n_dropped_per_host": 0,
        "n_dropped_n_max": 0,
        "n_hosts": 0,
        "warnings": warnings,
        "reason": "",
        "room_type": room_type,
        "query_quartier": query_quartier,
        "query_title_used": bool(query_title.strip()),
        "query_text_source": None,
        "score_components": [],
    }

    # --- préconditions
    if not room_type:
        warnings.append("Type de chambre (room_type) absent : recherche impossible ; filtre strict jamais relâché.")
        empty_result["reason"] = "room_type_missing"
        return empty_result

    try:
        query_lat = float(query.latitude); query_lon = float(query.longitude)
    except (TypeError, ValueError):
        warnings.append("Coordonnées invalides."); empty_result["reason"] = "invalid_coordinates"; return empty_result
    if not (math.isfinite(query_lat) and math.isfinite(query_lon)):
        warnings.append("Coordonnées non finies."); empty_result["reason"] = "invalid_coordinates"; return empty_result
    if not in_paris(query_lat, query_lon):
        warnings.append("Logement hors de Paris intra-muros ; recherche non effectuée.")
        empty_result["reason"] = "query_outside_paris"
        return empty_result

    pool_source = listings if listings is not None else load_listings()

    # --- filtre dur room_type + valides + Paris
    valid: list[dict[str, Any]] = []
    for c in pool_source:
        if _str(c.get("room_type")) != room_type:
            continue                          # filtre strict, jamais relâché
        if current_id and _str(c.get("id")) == current_id:
            continue
        if _num(c.get("price_clean"), None) is None or float(c["price_clean"]) <= 0:
            continue                          # prix affiché exploitable
        clat = _num(c.get("latitude"), None); clon = _num(c.get("longitude"), None)
        if clat is None or clon is None:
            continue                          # coordonnées valides
        if not in_paris(clat, clon):
            continue                          # Paris intra-muros
        # enrichir distance + match quartier
        c2 = dict(c)
        c2["distance_m"] = haversine_m(query_lat, query_lon, clat, clon)
        c2["same_quartier"] = bool(query_quartier) and _str(c.get("neighbourhood_cleansed")) == query_quartier
        valid.append(c2)

    if not valid:
        warnings.append("Aucune annonce ne respecte les filtres durs + `room_type` + Paris + prix + coordonnées.")
        empty_result["reason"] = "no_candidates_after_hard_filters"
        empty_result["warnings"] = warnings
        return empty_result

    schedule = sorted({int(r) for r in radius_schedule_m if int(r) > 0 and int(r) <= r_max_m} or list(RADIUS_SCHEDULE_M))
    if r_max_m and schedule[-1] != r_max_m:
        schedule = sorted(set(schedule + [int(r_max_m)]))

    # --- stage 1 : même quartier
    n_same_total = sum(1 for c in valid if c["same_quartier"])
    pool: list[dict[str, Any]] = []
    r_used_m = 0
    expansion_stage = "same_quartier"
    expansion = False

    if query_quartier:
        same_quartier_pool = [c for c in valid if c["same_quartier"]]
        if len(same_quartier_pool) >= n_min:
            pool = same_quartier_pool
            r_used_m = 0
            expansion_stage = "same_quartier"
        else:
            pool = same_quartier_pool
            # élargissement progressif
            expansion_stage = "expanded"
            for r in schedule:
                near = [c for c in valid if c["distance_m"] <= r]
                pool = near                  # inclut même quartier + quartiers voisins + paris restant si r le permet
                if len(pool) >= n_min:
                    r_used_m = r
                    expansion = r > 0
                    break
            else:
                r_used_m = schedule[-1] if schedule else r_max_m
                expansion = r_used_m > 0
    else:
        # pas de quartier : élargissement géographique direct
        for r in schedule:
            pool = [c for c in valid if c["distance_m"] <= r]
            if len(pool) >= n_min:
                r_used_m = r; expansion = r > 0; expansion_stage = "expanded"; break
        else:
            r_used_m = schedule[-1] if schedule else r_max_m
            expansion = r_used_m > 0
            pool = [c for c in valid if c["distance_m"] <= r_used_m]
            expansion_stage = "expanded"

    n_pool = len(pool)

    if expansion and n_pool > n_same_total:
        warnings.append(
            f"Expansion géographique progressive : rayon utilisé {r_used_m} m "
            f"(max {r_max_m} m) ; {n_same_total} annonce(s) dans le même quartier + "
            f"{n_pool - n_same_total} dans les quartiers voisins ; filtre `room_type` jamais relâché."
        )
    if query_quartier and n_same_total < n_min:
        warnings.append(
            f"Moins de {n_min} annonces dans le même quartier ({n_same_total}) "
            "pour ce `room_type` ; recherche élargie."
        )

    # --- scoring
    query_text, query_text_source = _query_text(
        query,
        query_title=query_title,
        query_description_clean=query_description_clean,
        query_description_nlp=query_description_nlp,
    )
    candidate_texts: list[str] = []
    candidate_text_sources: list[str] = []
    for c in pool:
        text, source = _candidate_text(c)
        candidate_texts.append(text)
        candidate_text_sources.append(source)

    text_scores = _text_scores(query_text, candidate_texts)

    scored: list[dict[str, Any]] = []
    for idx, c in enumerate(pool):
        components = _score_components(
            c, query,
            query_quartier=query_quartier,
            query_title=query_title,
            query_description_clean=query_description_clean or "",
            query_description_nlp=query_description_nlp,
        )
        components["text"] = text_scores[idx]      # None si pas de texte
        score, contributions = _weighted_score(components)
        out = _public_comparable(c, rank_pending=True)
        out["distance_m"] = round(float(c["distance_m"]), 1) if math.isfinite(c["distance_m"]) else None
        out["distance_km"] = round(float(c["distance_m"]) / 1000.0, 3) if math.isfinite(c["distance_m"]) else None
        out["same_quartier"] = bool(c["same_quartier"])
        out["source_geo"] = "same_quartier" if c["same_quartier"] else "quartiers_voisins"
        out["score"] = score
        out["score_breakdown"] = contributions
        out["score_components_available"] = sorted(contributions.keys())
        out["text_score"] = components.get("text")
        out["text_source"] = candidate_text_sources[idx]
        out["query_text_source"] = query_text_source
        out["query_title_used"] = bool(query_title.strip())
        # similarité structurelle (dispo)
        struct_keys = ("accommodates", "property_type", "bedrooms", "beds", "bathroom_count", "quartier_match")
        struct_vals = [components[k] for k in struct_keys if components.get(k) is not None]
        out["similarity_structurelle"] = round(sum(struct_vals) / len(struct_vals), 4) if struct_vals else None
        scored.append(out)

    scored.sort(key=lambda x: (x["score"] is None, -(x["score"] or 0.0), x["distance_m"] if x["distance_m"] is not None else float("inf")))

    # --- sélection top-k + max per host
    hosts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    n_dropped_per_host = 0
    n_dropped_n_max = 0
    for c in scored:
        if len(selected) >= n_max:
            n_dropped_n_max += 1
            continue
        host_key = _str(c.get("host_id")) or f"__id__{c.get('id') or len(selected)}"
        if hosts.get(host_key, 0) >= max_per_host:
            n_dropped_per_host += 1
            continue
        hosts[host_key] = hosts.get(host_key, 0) + 1
        selected.append(c)

    for rank, c in enumerate(selected, start=1):
        c["rank"] = rank

    n_returned = len(selected)
    n_hosts = len(hosts)
    n_same_selected = sum(1 for c in selected if c["same_quartier"])
    n_neighboring = n_returned - n_same_selected

    # avertissements
    if n_returned < n_min:
        warnings.append(
            f"Moins de {n_min} comparables disponibles après expansion jusqu'à "
            f"{r_max_m} m et filtres durs : {n_returned} renvoyée(s). "
            "Filtres NON relâchés artificiellement."
        )
    if n_dropped_per_host:
        warnings.append(
            f"{n_dropped_per_host} annonce(s) écartée(s) par la règle max {max_per_host} "
            "par `host_id`. Aucune détection supplémentaire de doublons physiques."
        )
    if n_dropped_n_max:
        warnings.append(f"{n_dropped_n_max} annonce(s) disponible(s) au-delà du maximum {n_max}.")
    if n_returned > 0:
        # données manquantes + diversité
        n_missing_bathroom = sum(1 for c in selected if c.get("bathroom_count") is None)
        if n_missing_bathroom:
            warnings.append(f"Salles de bain non renseignées pour {n_missing_bathroom}/{n_returned} comparable(s) ; manquant ≠ zéro.")
        n_missing_name = sum(1 for c in selected if not c.get("name_clean"))
        n_missing_desc = sum(1 for c in selected if c.get("text_source") == "none")
        n_fallback_desc = sum(1 for c in selected if c.get("text_source") == "description_clean")
        if n_missing_name:
            warnings.append(f"Titre `name_clean` vide pour {n_missing_name} comparable(s) ; scoring texte réduit aux descriptions.")
        if n_missing_desc:
            warnings.append(f"Titre+description indisponibles pour {n_missing_desc} comparable(s) ; gardés sans score descriptif.")
        if n_fallback_desc:
            warnings.append(f"{n_fallback_desc} comparable(s) utilisent `description_clean` faute de `description_nlp`.")
        type_counts: dict[str, int] = {}
        for c in selected:
            type_counts[c.get("property_type") or "inconnu"] = type_counts.get(c.get("property_type") or "inconnu", 0) + 1
        if type_counts and max(type_counts.values()) / n_returned >= 0.8:
            top = max(type_counts, key=type_counts.get)
            warnings.append(f"Diversité limitée : « {top} » représente {max(type_counts.values())}/{n_returned} des comparables.")
        if n_hosts and n_returned / n_hosts >= 1.5:
            warnings.append(f"Concentration chez certains hôtes : {n_returned} annonces pour {n_hosts} `host_id` (max {max_per_host}/hôte).")
        warnings.append(
            "Aucune détection supplémentaire de doublons physiques (absence de clé logement physique) ; "
            "doublons `name_clean`, `description`, `lat/lon` connus mais non exclus."
        )
    else:
        warnings.append("Informations insuffisantes ; aucun comparable vérifié à présenter.")

    return {
        "comparables": selected,
        "n_returned": n_returned,
        "n_pool": n_pool,
        "n_min": n_min,
        "n_max": n_max,
        "r_used_m": r_used_m,
        "r_max_m": r_max_m,
        "expansion": expansion or r_used_m > 0,
        "expansion_stage": expansion_stage,
        "radius_schedule_m": schedule,
        "n_same_quartier": n_same_total,
        "n_same_quartier_selected": n_same_selected,
        "n_neighboring_quartier": n_neighboring,
        "n_dropped_per_host": n_dropped_per_host,
        "n_dropped_n_max": n_dropped_n_max,
        "n_hosts": n_hosts,
        "n_pool_by_host": None,
        "warnings": warnings,
        "reason": "ok" if n_returned else "insufficient",
        "room_type": room_type,
        "query_quartier": query_quartier,
        "query_text_source": query_text_source,
        "query_title_used": bool(query_title.strip()),
        "score_components": sorted(WEIGHTS.keys()),
        "weights": dict(WEIGHTS),
        "score_weights_status": "proposition documentée, validation scientifique ultérieure requise",
        "price_used_in_score": False,
        "max_per_host": max_per_host,
    }


def _public_comparable(candidate: dict[str, Any], *, rank_pending: bool = False) -> dict[str, Any]:
    """Carte conversationnelle + tableau comparatif + score + provenance,
    construit UNIQUEMENT depuis des champs vérifiés. Données manquantes
    renvoyées `None`, jamais zéro inventé."""
    return {
        "id": _str(candidate.get("id")) or None,
        "host_id": _str(candidate.get("host_id")) or None,
        "price_clean": _num(candidate.get("price_clean"), None),
        "prix_par_nuit": _num(candidate.get("price_clean"), None),
        "title": _str(candidate.get("name_clean")) or None,
        "name_clean": _str(candidate.get("name_clean")) or None,
        "quartier": _str(candidate.get("neighbourhood_cleansed")) or None,
        "neighbourhood_cleansed": _str(candidate.get("neighbourhood_cleansed")) or None,
        "distance_m": _num(candidate.get("distance_m"), None),
        "property_type": _str(candidate.get("property_type")) or None,
        "room_type": _str(candidate.get("room_type")) or None,
        "accommodates": _num(candidate.get("accommodates"), None),
        "bedrooms": _num(candidate.get("bedrooms"), None),
        "beds": _num(candidate.get("beds"), None),
        "bathroom_count": _num(candidate.get("bathroom_count"), None),   # None = manquant, pas zéro
        "minimum_nights": _num(candidate.get("minimum_nights"), None),
        "maximum_nights": _num(candidate.get("maximum_nights"), None),
        "latitude": _num(candidate.get("latitude"), None),
        "longitude": _num(candidate.get("longitude"), None),
        "rank": candidate.get("rank"),
        "source_dataset": str(DATASET_PATH),
    }
