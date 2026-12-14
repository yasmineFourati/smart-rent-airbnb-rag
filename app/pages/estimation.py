"""Page 1 — Accueil & Estimation.

Formulaire en 4 blocs : localisation (carte interactive + quartier + coordonnées),
capacité et caractéristiques, conditions de réservation, description. La soumission
valide la saisie, recalcule le quartier effectif, lance l'inférence puis bascule
vers la page Résultat.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from streamlit.errors import StreamlitAPIException  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from src import formatting, geo, inference, text, ui, validation  # noqa: E402
from src.artifacts import ArtifactError, get_artifacts  # noqa: E402
from src.map import build_picker_map  # noqa: E402


def _on_quartier_change() -> None:
    """Le choix d'un quartier place les coordonnées sur son centroïde."""
    quartier = st.session_state.get("sr_quartier")
    if quartier:
        latitude, longitude = geo.centroid_of(str(quartier))
        st.session_state["sr_lat"] = latitude
        st.session_state["sr_lon"] = longitude


def _section(title: str, index: int) -> None:
    st.markdown(
        f"<div class='sr-section-title'>"
        f"<span class='sr-section-index'>{index}</span>{title}</div>",
        unsafe_allow_html=True,
    )


def _goto(page_key: str) -> None:
    """Navigation vers une page déclarée dans le routeur (Home.py)."""
    pages = st.session_state.get("_sr_pages") or {}
    target = pages.get(page_key)
    if target is None:  # routeur absent : chemin relatif au point d'entrée
        st.switch_page(f"pages/{page_key}.py")
        return
    try:
        st.switch_page(target)
    except StreamlitAPIException:
        st.switch_page(f"pages/{page_key}.py")


# ---------------------------------------------------------------------------
# État, erreurs éventuelles de la soumission précédente
# ---------------------------------------------------------------------------

ui.init_state()

ui.render_header(
    "Estimez votre nuitée à Paris",
    "Renseignez les caractéristiques de votre annonce : le modèle estime un "
    "prix par nuitée en contexte <b>cold-start</b>, c'est-à-dire sans utiliser "
    "aucun historique d'hôte (ancienneté, avis, occupation).",
)

pending_errors = st.session_state.pop("sr_errors", None)
pending_warnings = st.session_state.pop("sr_warnings", None)
if pending_errors:
    for message in pending_errors:
        st.error(message)
if pending_warnings:
    for message in pending_warnings:
        st.warning(message)

try:
    with st.spinner("Chargement du modèle…"):
        artifacts = get_artifacts()
except ArtifactError as exc:
    st.error(
        "Le modèle n'a pas pu être chargé. Vérifiez que les artefacts du "
        "Notebook 09 sont présents dans le projet."
    )
    st.caption(str(exc))
    st.stop()

quartiers = geo.load_centroids()["quartier"].tolist()
property_types = artifacts.property_types()
room_types = artifacts.room_types()

# ---------------------------------------------------------------------------
# 1. Localisation
# ---------------------------------------------------------------------------

_section("Localisation", 1)

map_column, form_column = st.columns([3, 2], gap="large")

with map_column:
    st.caption(
        "Cliquez sur la carte pour placer votre annonce : les coordonnées et le "
        "quartier sont mis à jour dans le formulaire."
    )
    picked = st_folium(
        build_picker_map(
            float(st.session_state["sr_lat"]),
            float(st.session_state["sr_lon"]),
        ),
        key="sr_picker_map",
        height=340,
        use_container_width=True,
        returned_objects=["last_clicked", "last_object_clicked"],
    )

    clicked = None
    if isinstance(picked, dict):
        clicked = picked.get("last_object_clicked") or picked.get("last_clicked")
    if isinstance(clicked, dict) and "lat" in clicked and "lng" in clicked:
        latitude, longitude = float(clicked["lat"]), float(clicked["lng"])
        if (
            abs(latitude - float(st.session_state["sr_lat"])) > 1e-9
            or abs(longitude - float(st.session_state["sr_lon"])) > 1e-9
        ):
            ui.set_location(latitude, longitude)

with form_column:
    st.selectbox(
        "Quartier",
        quartiers,
        key="sr_quartier",
        on_change=_on_quartier_change,
        help="Choisir un quartier place automatiquement les coordonnées sur "
             "son centroïde (moyenne réelle des annonces).",
    )
    latitude_column, longitude_column = st.columns(2)
    with latitude_column:
        st.number_input(
            "Latitude",
            key="sr_lat",
            min_value=48.0,
            max_value=49.5,
            step=0.00001,
            format="%.5f",
            help=f"Observées dans le jeu d'entraînement : "
                 f"{geo.config.LAT_MIN} à {geo.config.LAT_MAX}.",
        )
    with longitude_column:
        st.number_input(
            "Longitude",
            key="sr_lon",
            min_value=1.5,
            max_value=3.5,
            step=0.00001,
            format="%.5f",
            help=f"Observées dans le jeu d'entraînement : "
                 f"{geo.config.LON_MIN} à {geo.config.LON_MAX}.",
        )
    st.caption(
        "Le quartier effectivement utilisé par le modèle est recalculé au plus "
        "proche des coordonnées au moment de l'estimation."
    )

# ---------------------------------------------------------------------------
# 2. Capacité et caractéristiques
# ---------------------------------------------------------------------------

_section("Capacité et caractéristiques", 2)

row1 = st.columns(4)
with row1[0]:
    st.number_input(
        "Voyageurs", key="sr_accommodates",
        min_value=1, max_value=30, step=1,
        help=f"Observé dans le jeu d'entraînement : "
             f"{validation.config.ACCOMMODATES_MIN} à "
             f"{validation.config.ACCOMMODATES_MAX}.",
    )
with row1[1]:
    st.number_input(
        "Chambres", key="sr_bedrooms",
        min_value=0.0, max_value=20.0, step=1.0, format="%.1f",
    )
with row1[2]:
    st.number_input(
        "Lits", key="sr_beds",
        min_value=1.0, max_value=30.0, step=1.0, format="%.1f",
    )
with row1[3]:
    st.number_input(
        "Salles de bain", key="sr_bathroom",
        min_value=0.0, max_value=20.0, step=0.5, format="%.1f",
        help="Laisser à 0 en cas d'inconnu : la médiane du jeu de données "
             "sera utilisée (1,0), exactement comme à l'entraînement.",
    )

row2 = st.columns(2)
with row2[0]:
    st.selectbox(
        "Type de bien", property_types, key="sr_property_type",
        help="42 catégories observées à l'entraînement ; une valeur inconnue "
             "serait ignorée par le modèle.",
    )
with row2[1]:
    st.selectbox("Type de chambre", room_types, key="sr_room_type")

# ---------------------------------------------------------------------------
# 3. Conditions de réservation
# ---------------------------------------------------------------------------

_section("Conditions de réservation", 3)

conditions = st.columns(2)
with conditions[0]:
    st.number_input(
        "Séjour minimum (nuits)", key="sr_min_nights",
        min_value=1.0, max_value=500.0, step=1.0, format="%.0f",
    )
with conditions[1]:
    st.number_input(
        "Séjour maximum (nuits)", key="sr_max_nights",
        min_value=1.0, max_value=3650.0, step=1.0, format="%.0f",
    )

# ---------------------------------------------------------------------------
# 4. Description
# ---------------------------------------------------------------------------

_section("Description de l'annonce", 4)

st.text_area(
    "Description (description_clean)",
    key="sr_description",
    height=170,
    placeholder="Décrivez votre logement, son environnement, ses équipements…",
    help="C'est le seul texte utilisé par le modèle D200 : le titre de "
         "l'annonce n'est pas consommé.",
)

with st.expander("Aperçu du texte envoyé au modèle"):
    cleaned = text.prepare_description(
        str(st.session_state.get("sr_description") or "")
    )
    if cleaned:
        st.markdown("<div class='sr-quote'>" + cleaned + "</div>",
                    unsafe_allow_html=True)
        st.caption(
            f"{len(cleaned)} caractères après nettoyage (blocs légaux, URL, "
            "e-mails et séparateurs décoratifs retirés, comme à l'entraînement)."
        )
    else:
        st.caption("Aucun texte : seule la partie tabulaire sera utilisée.")

st.caption(
    "Le titre (name_clean) n'est pas utilisé par ce modèle — seule la "
    "description alimente les 200 composantes de texte."
)

# ---------------------------------------------------------------------------
# Soumission
# ---------------------------------------------------------------------------

st.markdown("---")

if st.button("Estimer mon prix", type="primary"):
    item = ui.listing_from_state()
    selected_quartier = item.neighbourhood_cleansed

    check = validation.validate_listing(
        item,
        known_quartiers=quartiers,
        known_property_types=property_types,
        known_room_types=room_types,
    )

    # Blocage avant tout calcul : sur des coordonnées invalides, recalculer le
    # quartier le plus proche n'aurait aucun sens (le point est hors de Paris).
    if not check.ok:
        st.session_state["sr_errors"] = check.errors
        st.session_state["sr_warnings"] = check.warnings
        st.rerun()

    # Quartier effectif : le plus proche des coordonnées saisies.
    effective_quartier, distance_km = geo.nearest_quartier(
        item.latitude, item.longitude
    )
    notice = None
    if effective_quartier != selected_quartier:
        item.neighbourhood_cleansed = effective_quartier
        notice = (
            f"Quartier ajusté : « {selected_quartier} » → « {effective_quartier} » "
            f"({distance_km * 1000:.0f} m), le plus proche des coordonnées saisies."
        )

    with st.spinner("Calcul en cours…"):
        prediction = inference.predict_nightly_price(item, artifacts)

    st.session_state["sr_prediction"] = {
        "price": prediction.price,
        "item": item,
        "quartier_effectif": item.neighbourhood_cleansed,
        "quartier_saisi": selected_quartier,
        "quartier_distance_km": distance_km,
        "notice": notice,
        "tabular_dim": prediction.tabular_dim,
        "svd_dim": prediction.svd_dim,
        "total_dim": prediction.total_dim,
        "tfidf_nonzero": prediction.tfidf_nonzero,
        "description_length": prediction.description_length,
        "description_empty": prediction.description_empty,
        "warnings": check.warnings,
        "quartier_stats": geo.quartier_stats(item.neighbourhood_cleansed),
        "formatting": formatting.format_price(prediction.price),
    }
    st.session_state["sr_notice"] = None
    _goto("resultat")
