"""Cartes : centroïdes réels, GeoJSON officiel, construction Folium."""

from __future__ import annotations

import pytest

from src import config, geo
from src.map import TILES, build_paris_map, build_picker_map


# --- centroïdes ---------------------------------------------------------------

def test_centroids_file_exists():
    assert config.PATH_CENTROIDS.exists(), (
        "quartier_centroids.csv absent : exécuter scripts/build_app_assets.py"
    )


def test_centroids_cover_20_quartiers():
    frame = geo.load_centroids()
    assert len(frame) == 20
    assert frame["quartier"].is_unique
    assert set(frame.columns) >= {
        "quartier", "latitude", "longitude", "n_listings", "mean_price"
    }


def test_centroids_are_inside_paris():
    frame = geo.load_centroids()
    assert frame["latitude"].between(config.LAT_MIN, config.LAT_MAX).all()
    assert frame["longitude"].between(config.LON_MIN, config.LON_MAX).all()


def test_centroids_total_matches_dataset():
    """Les effectifs somment au nombre d'annonces du jeu de données."""
    frame = geo.load_centroids()
    assert int(frame["n_listings"].sum()) == 40326


def test_centroid_lookup():
    latitude, longitude = geo.centroid_of("Popincourt")
    assert latitude == pytest.approx(48.859826, abs=1e-5)
    assert longitude == pytest.approx(2.377957, abs=1e-5)


def test_centroid_of_unknown_quartier_falls_back_to_paris():
    assert geo.centroid_of("Inexistant") == config.PARIS_CENTER


def test_quartier_stats():
    stats = geo.quartier_stats("Louvre")
    assert stats is not None
    assert stats["n_listings"] > 1000
    assert stats["mean_price"] > 0
    assert geo.quartier_stats("Inexistant") is None


# --- quartier le plus proche ---------------------------------------------------

def test_nearest_quartier_at_centroid_is_exact():
    latitude, longitude = geo.centroid_of("Passy")
    quartier, distance = geo.nearest_quartier(latitude, longitude)
    assert quartier == "Passy"
    assert distance < 0.01


def test_nearest_quartier_of_test_entry():
    quartier, distance = geo.nearest_quartier(48.86159, 2.37952)
    assert quartier == "Popincourt"
    assert distance < 1.0


def test_nearest_quartier_never_returns_empty():
    quartier, distance = geo.nearest_quartier(48.8566, 2.3522)
    assert quartier in geo.load_centroids()["quartier"].tolist()
    assert distance >= 0.0


# --- GeoJSON ------------------------------------------------------------------

def test_geojson_exists_and_has_20_features():
    data = geo.load_geojson()
    assert len(data["features"]) == 20


def test_geojson_names_match_model_quartiers():
    geo_names = {
        f["properties"]["l_aroff"] for f in geo.geojson_features()
    }
    data_names = set(geo.load_centroids()["quartier"])
    assert geo_names == data_names


def test_geojson_geometry_is_polygon():
    for feature in geo.geojson_features():
        assert feature["geometry"]["type"] == "Polygon"
        assert feature["geometry"]["coordinates"]


def test_quartier_polygon_center_is_in_paris():
    for quartier in ("Louvre", "Passy", "Buttes-Chaumont"):
        latitude, longitude = geo.quartier_polygon_center(quartier)
        assert config.LAT_MIN <= latitude <= config.LAT_MAX
        assert config.LON_MIN <= longitude <= config.LON_MAX


# --- construction des cartes ----------------------------------------------------

def test_paris_map_builds():
    map_ = build_paris_map(selected_quartier="Popincourt")
    assert type(map_).__name__ == "Map"
    assert len(map_._children) > 0


def test_paris_map_contains_choropleth_and_markers():
    map_ = build_paris_map(selected_quartier="Popincourt")
    types = {type(child).__name__ for child in map_._children.values()}
    assert "Choropleth" in types
    assert "CircleMarker" in types
    assert "Marker" not in types  # aucune annonce communiquée


def test_paris_map_shows_listing_marker_when_given():
    map_ = build_paris_map(
        selected_quartier="Popincourt",
        listing=(48.86159, 2.37952),
        price=264.40,
    )
    types = {type(child).__name__ for child in map_._children.values()}
    assert "Marker" in types
    rendered = map_.get_root().render()
    assert "264.40" in rendered


def test_paris_map_without_choropleth():
    map_ = build_paris_map(show_choropleth=False)
    types = {type(child).__name__ for child in map_._children.values()}
    assert "Choropleth" not in types
    assert "CircleMarker" in types


def test_picker_map_builds_with_listing_marker():
    map_ = build_picker_map(48.86159, 2.37952)
    types = {type(child).__name__ for child in map_._children.values()}
    assert "Marker" in types
    assert "CircleMarker" in types


def test_no_private_api_key_is_used():
    """Fond OpenStreetMap : aucune clé privée, aucun jeton."""
    assert TILES == "OpenStreetMap"
    rendered = build_paris_map().get_root().render()
    lowered = rendered.lower()
    for forbidden in ("apikey", "api_key", "access_token", "token=", "key="):
        assert forbidden not in lowered, f"Jeton détecté dans la carte : {forbidden}"
    assert "openstreetmap.org" in lowered


def test_map_render_contains_quartier_labels():
    rendered = build_paris_map(selected_quartier="Popincourt").get_root().render()
    assert "Popincourt" in rendered
    assert "Prix moyen observé" in rendered


def test_legend_is_scaled_to_the_container():
    """La légende du choropleth est un SVG de 450 px de large : dans un
    conteneur étroit elle débordait. Le style doit être rendu (ajouté à
    ``get_root().html``, pas au root) et cibler le SVG."""
    rendered = build_paris_map().get_root().render()
    assert ".legend svg" in rendered
    assert "max-width: 100%" in rendered
    # Vérifie que le style est bien dans le document rendu (et non perdu).
    assert rendered.count("<style>") >= 1


def test_legend_style_not_injected_when_no_choropleth():
    rendered = build_paris_map(show_choropleth=False).get_root().render()
    assert ".legend svg" not in rendered
