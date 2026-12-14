"""Page 3 — Carte interactive de Paris.

20 quartiers : frontières officielles (Open Data Paris), centroïdes et prix
moyens réels calculés sur les 40 326 annonces du jeu de données. Un clic sur la
carte met à jour les coordonnées et le quartier du formulaire de la page 1.
Fond de plan OpenStreetMap : aucune clé privée n'est utilisée.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from src import config, formatting, geo, ui  # noqa: E402
from src.map import build_paris_map  # noqa: E402


def _on_map_quartier_change() -> None:
    """Sélection d'un quartier dans le panneau : positionne le formulaire."""
    quartier = st.session_state.get("sr_quartier")
    if quartier:
        latitude, longitude = geo.centroid_of(str(quartier))
        st.session_state["sr_lat"] = float(latitude)
        st.session_state["sr_lon"] = float(longitude)


ui.init_state()

ui.render_header(
    "Carte de Paris",
    "Prix moyens observés par quartier, frontières officielles et sélection "
    "de la localisation de votre annonce.",
)

# Notice de synchronisation éventuelle (posée par un clic sur la carte).
notice = st.session_state.pop("sr_notice", None)
if notice:
    st.success(notice)

st.session_state.setdefault("sr_map_choropleth", True)

# --- carte (rendue en premier : un clic met à jour les champs ci-dessous) ----
map_column, panel_column = st.columns([7, 4], gap="large")

with map_column:
    picked = st_folium(
        build_paris_map(
            selected_quartier=str(st.session_state.get("sr_quartier") or ""),
            listing=(
                float(st.session_state["sr_lat"]),
                float(st.session_state["sr_lon"]),
            ),
            show_choropleth=bool(st.session_state.get("sr_map_choropleth", True)),
        ),
        key="sr_paris_map",
        height=560,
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
            st.session_state["sr_notice"] = (
                f"Localisation mise à jour : {latitude:.5f}, {longitude:.5f} "
                f"(quartier « {st.session_state['sr_quartier']} »). "
                "Elle sera reprise dans le formulaire."
            )
            st.rerun()

with panel_column:
    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>1</span>Sélection</div>",
        unsafe_allow_html=True,
    )
    st.selectbox(
        "Quartier",
        geo.load_centroids()["quartier"].tolist(),
        key="sr_quartier",
        on_change=_on_map_quartier_change,
        help="Choisir un quartier place le marqueur sur son centroïde et met "
             "à jour le formulaire de la page d'accueil.",
    )

    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>2</span>Position courante</div>",
        unsafe_allow_html=True,
    )
    # Une seule carte : deux colonnes seraient trop étroites dans ce panneau
    # (les valeurs à 5 décimales se coupaient en plusieurs lignes).
    st.markdown(
        "<div class='sr-kpi'>"
        "<div class='sr-kpi-label'>Latitude, longitude</div>"
        f"<div class='sr-kpi-value'>"
        f"{float(st.session_state['sr_lat']):.5f}, "
        f"{float(st.session_state['sr_lon']):.5f}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    quartier_stats = geo.quartier_stats(str(st.session_state.get("sr_quartier")))
    if quartier_stats:
        st.markdown(
            "<div class='sr-section-title'>"
            "<span class='sr-section-index'>3</span>Quartier sélectionné</div>",
            unsafe_allow_html=True,
        )
        rows = [
            ("Nom", quartier_stats["quartier"]),
            ("Prix moyen observé",
             formatting.format_price(quartier_stats["mean_price"])),
            ("Annonces",
             formatting.format_count(quartier_stats["n_listings"])),
            ("Centroïde",
             f"{quartier_stats['latitude']:.5f}, "
             f"{quartier_stats['longitude']:.5f}"),
        ]
        body = "".join(
            f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in rows
        )
        st.markdown(f"<table class='sr-card'>{body}</table>", unsafe_allow_html=True)

    st.toggle(
        "Afficher le prix moyen par quartier",
        key="sr_map_choropleth",
        help="Carte thermique fondée sur les prix réellement observés.",
    )

    st.markdown(
        "<div class='sr-quote'>Cliquez sur un marqueur de quartier ou "
        "n'importe où sur la carte pour positionner votre annonce. La "
        "sélection est reprise automatiquement par le formulaire.</div>",
        unsafe_allow_html=True,
    )

    if st.button("Utiliser dans le formulaire", type="primary"):
        pages = st.session_state.get("_sr_pages") or {}
        target = pages.get("estimation")
        try:
            st.switch_page(target if target is not None else "pages/estimation.py")
        except Exception:
            st.page_link("pages/estimation.py", label="Ouvrir le formulaire",
                         icon="🏠")

# --- provenance des données ---------------------------------------------------
st.markdown(
    "<div class='sr-footer'>"
    "Frontières : Open Data Paris, jeu de données « arrondissements » "
    "(20 polygones, fichier embarqué). "
    "Centroïdes et prix moyens : moyennes calculées sur les 40 326 annonces "
    "du jeu de données (script scripts/build_app_assets.py). "
    "Fond de plan : OpenStreetMap — aucune clé privée."
    "</div>",
    unsafe_allow_html=True,
)
st.caption(
    f"Cadre d'entraînement : latitude {config.LAT_MIN}–{config.LAT_MAX}, "
    f"longitude {config.LON_MIN}–{config.LON_MAX}."
)
