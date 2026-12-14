"""Géographie : centroïdes réels par quartier, quartier le plus proche, GeoJSON.

Source des centroïdes : moyenne des ``latitude`` / ``longitude`` des 40 326
annonces du jeu de données (générée par ``scripts/build_app_assets.py``, écriture
uniquement dans ``app/assets/quartier_centroids.csv``).

Source des frontières : Open Data Paris, jeu de données « arrondissements »
(20 polygones, champ ``l_aroff`` correspondant exactement aux 20 quartiers du
jeu de données), embarqué dans ``app/assets/paris_arrondissements.geojson``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import pandas as pd

from . import config


class GeoError(RuntimeError):
    """Ressource géographique manquante ou invalide."""


# ---------------------------------------------------------------------------
# Centroïdes (données réelles)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_centroids() -> pd.DataFrame:
    """Charge les centroïdes par quartier (20 lignes)."""
    path = config.PATH_CENTROIDS
    if not path.exists():
        raise GeoError(
            f"Centroïdes introuvables : {path}. "
            "Exécuter scripts/build_app_assets.py pour les régénérer."
        )

    frame = pd.read_csv(path, encoding="utf-8")
    required = {"quartier", "latitude", "longitude", "n_listings", "mean_price"}
    missing = required - set(frame.columns)
    if missing:
        raise GeoError(f"Colonnes manquantes dans quartier_centroids.csv : {missing}")
    if len(frame) != 20:
        raise GeoError(f"20 quartiers attendus, {len(frame)} trouvés.")

    return frame


def centroid_of(quartier: str) -> tuple[float, float]:
    """Coordonnées du centroïde d'un quartier (fallback : centre de Paris)."""
    frame = load_centroids()
    match = frame.loc[frame["quartier"] == quartier]
    if match.empty:
        return config.PARIS_CENTER
    return float(match.iloc[0]["latitude"]), float(match.iloc[0]["longitude"])


def quartier_stats(quartier: str) -> dict | None:
    """Statistiques réelles d'un quartier (effectif, prix moyen)."""
    frame = load_centroids()
    match = frame.loc[frame["quartier"] == quartier]
    if match.empty:
        return None
    row = match.iloc[0]
    return {
        "quartier": str(row["quartier"]),
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "n_listings": int(row["n_listings"]),
        "mean_price": float(row["mean_price"]),
    }


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance grand-cercle en kilomètres."""
    radius = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def nearest_quartier(latitude: float, longitude: float) -> tuple[str, float]:
    """Quartier dont le centroïde est le plus proche des coordonnées données.

    Retourne ``(nom_du_quartier, distance_en_km)``.
    """
    frame = load_centroids()
    best_name, best_dist = "", float("inf")
    for row in frame.itertuples(index=False):
        dist = _haversine_km(latitude, longitude, row.latitude, row.longitude)
        if dist < best_dist:
            best_name, best_dist = str(row.quartier), dist
    return best_name, best_dist


# ---------------------------------------------------------------------------
# Frontières administratives (Open Data Paris)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_geojson() -> dict:
    """Charge le GeoJSON des 20 arrondissements de Paris."""
    path = config.PATH_GEOJSON
    if not path.exists():
        raise GeoError(f"GeoJSON introuvable : {path}.")

    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    features = data.get("features", [])
    if len(features) != 20:
        raise GeoError(f"20 arrondissements attendus, {len(features)} trouvés.")

    names = {f.get("properties", {}).get("l_aroff") for f in features}
    quartiers = set(load_centroids()["quartier"])
    if names != quartiers:
        raise GeoError(
            "Les noms du GeoJSON ne correspondent pas aux quartiers du modèle : "
            f"seulement en GeoJSON {sorted(names - quartiers)} / "
            f"seulement dans les données {sorted(quartiers - names)}."
        )

    return data


def geojson_features() -> list[dict]:
    return load_geojson()["features"]


def quartier_polygon_center(quartier: str) -> tuple[float, float]:
    """Centre approximatif (barycentre des sommets) d'un polygone d'arrondissement."""
    for feature in geojson_features():
        if feature["properties"].get("l_aroff") != quartier:
            continue
        geometry = feature.get("geometry") or {}
        rings = geometry.get("coordinates", [])
        points: list[tuple[float, float]] = []
        for ring in rings:
            for lon, lat in ring:
                points.append((lat, lon))
        if points:
            return (
                sum(p[0] for p in points) / len(points),
                sum(p[1] for p in points) / len(points),
            )
    return centroid_of(quartier)
