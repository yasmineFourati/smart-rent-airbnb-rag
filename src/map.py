"""Construction des cartes Folium (page Résultat et page Carte de Paris).

Fond de plan OpenStreetMap : aucune clé privée n'est utilisée. Les clics sont
repris par ``streamlit-folium`` (``last_clicked`` / ``last_object_clicked``)
puis convertis en quartier par ``geo.nearest_quartier``.
"""

from __future__ import annotations

import folium

from . import config, geo

TILES = "OpenStreetMap"
LISTING_COLOR = "#FF385C"      # rouge Airbnb
QUARTIER_COLOR = "#384A5C"     # anthracite


def base_map(location=None, zoom_start: int | None = None) -> folium.Map:
    """Carte de base centrée sur Paris, sans clé privée."""
    return folium.Map(
        location=list(location or config.PARIS_CENTER),
        zoom_start=zoom_start or config.PARIS_ZOOM,
        tiles=TILES,
        control_scale=True,
        prefer_canvas=True,
    )


def _add_quartier_markers(
    map_: folium.Map,
    selected_quartier: str | None = None,
) -> None:
    """Marcateurs circulaires au centroïde de chaque quartier (données réelles)."""
    frame = geo.load_centroids()
    for row in frame.itertuples(index=False):
        selected = row.quartier == selected_quartier
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=13 if selected else 9,
            color=LISTING_COLOR if selected else QUARTIER_COLOR,
            weight=3 if selected else 2,
            fill=True,
            fill_color=LISTING_COLOR if selected else "#FFFFFF",
            fill_opacity=0.95 if selected else 0.85,
            tooltip=(
                f"<b>{row.quartier}</b><br>"
                f"Prix moyen observé : {row.mean_price:,.2f} €<br>"
                f"Annonces : {row.n_listings:,}".replace(",", " ")
            ),
            popup=(
                f"<b>{row.quartier}</b><br>"
                f"Prix moyen : {row.mean_price:,.2f} € · "
                f"{row.n_listings} annonces"
            ),
            z_index_offset=1000 if selected else 0,
        ).add_to(map_)


def _add_choropleth(map_: folium.Map) -> None:
    """Choropleth du prix moyen observé par quartier (données réelles)."""
    frame = geo.load_centroids()
    folium.Choropleth(
        geo_data=geo.load_geojson(),
        data=frame,
        columns=["quartier", "mean_price"],
        key_on="feature.properties.l_aroff",
        fill_color="YlOrRd",
        fill_opacity=0.45,
        line_opacity=0.7,
        line_color="#FFFFFF",
        weight=1.5,
        # Légende volontairement courte : la carte est étroite dans son
        # conteneur et une légende longue débordait hors du cadre.
        legend_name="Prix moyen (€)",
        highlight=True,
        name="Prix moyen par quartier",
    ).add_to(map_)


def _constrain_legend(map_: folium.Map) -> None:
    """La légende du choropleth est un SVG **de largeur fixe (450 px)** créé par
    d3 : dans un conteneur étroit elle débordait du cadre. Elle est mise à
    l'échelle par rapport à la carte, et non pas rognée.

    NB : ``folium.Element`` doit être ajouté à ``get_root().html`` — ajouté
    directement au root, il n'est pas rendu (vérifié).
    """
    folium.Element(
        "<style>"
        ".legend, .maplegend { max-width: calc(100% - 16px); }"
        ".legend svg, .maplegend svg {"
        "  max-width: 100%;"
        "  width: auto;"
        "  height: auto;"
        "}"
        "</style>"
    ).add_to(map_.get_root().html)


def _add_listing_marker(
    map_: folium.Map,
    latitude: float,
    longitude: float,
    price: float | None = None,
) -> None:
    """Marqueur distinct de l'annonce en cours d'estimation."""
    label = "Votre annonce"
    if price is not None:
        label = f"Votre annonce · {price:,.2f} €".replace(",", " ")
    folium.Marker(
        location=[latitude, longitude],
        tooltip=f"<b>{label}</b>",
        popup=f"<b>{label}</b>",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
        z_index_offset=2000,
    ).add_to(map_)


def build_paris_map(
    selected_quartier: str | None = None,
    listing: tuple[float, float] | None = None,
    price: float | None = None,
    show_choropleth: bool = True,
) -> folium.Map:
    """Carte de Paris : choropleth + centroïdes cliquables + annonce éventuelle."""
    map_ = base_map()
    if show_choropleth:
        _add_choropleth(map_)
        _constrain_legend(map_)
    _add_quartier_markers(map_, selected_quartier)
    if listing is not None:
        _add_listing_marker(map_, listing[0], listing[1], price)
    folium.LayerControl(collapsed=False).add_to(map_)
    return map_


def build_picker_map(latitude: float, longitude: float) -> folium.Map:
    """Carte de sélection de la localisation (page 1), avec marqueur courant."""
    map_ = base_map(location=(latitude, longitude), zoom_start=14)
    _add_quartier_markers(map_, None)
    _add_listing_marker(map_, latitude, longitude, None)
    return map_
