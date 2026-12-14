"""Composants d'interface communs aux 4 pages (thème, en-tête, pied de page).

Ce module dépend de Streamlit : il n'est importé que par l'interface, jamais par
les tests de logique métier.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from . import config, formatting

# Clés de session partagées entre le formulaire (page 1) et la carte (page 3).
FORM_KEYS: dict[str, object] = {
    "sr_quartier": None,          # rempli à l'initialisation
    "sr_lat": 48.8566,
    "sr_lon": 2.3522,
    "sr_accommodates": 2,
    "sr_bedrooms": 1.0,
    "sr_beds": 1.0,
    "sr_bathroom": 1.0,
    "sr_property_type": "Entire rental unit",
    "sr_room_type": "Entire home/apt",
    "sr_min_nights": 1.0,
    "sr_max_nights": 30.0,
    "sr_description": "",
    "sr_prediction": None,
    "sr_notice": None,
}


# ---------------------------------------------------------------------------
# Thème
# ---------------------------------------------------------------------------

def inject_theme() -> None:
    """Injecte le CSS du thème Airbnb (lu depuis app/components/theme.css)."""
    css_path = config.APP_DIR / "components" / "theme.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# En-tête / pied de page
# ---------------------------------------------------------------------------

def render_logo(width: int = 110) -> None:
    """Affiche le logo officiel Airbnb téléchargé (aucun logo fabriqué)."""
    if config.PATH_LOGO_PNG.exists():
        st.image(str(config.PATH_LOGO_PNG), width=width)
    elif config.PATH_LOGO_SVG.exists():  # pragma: no cover - repli
        st.image(str(config.PATH_LOGO_SVG), width=width)


def render_header(title: str, subtitle: str | None = None) -> None:
    """En-tête commun : logo, titre, accroche et mention expérimentale."""
    left, right = st.columns([4, 3], vertical_alignment="center")
    with left:
        render_logo(width=104)
        st.markdown(f"# {title}")
        if subtitle:
            st.markdown(f"<div class='sr-legal'>{subtitle}</div>",
                        unsafe_allow_html=True)
    with right:
        st.markdown(formatting.experimental_badge(), unsafe_allow_html=True)


def render_footer() -> None:
    """Pied de page discret : origine des données et statut du modèle."""
    st.markdown(
        "<div class='sr-footer'>"
        "SmartRent Cold-Start · estimation expérimentale d'une nuitée à Paris · "
        "modèle <b>D200__HGB</b> (Early Fusion, Notebook 09) · "
        "données : annonces Airbnb publiques de Paris · "
        "frontières : Open Data Paris · logo : Airbnb (Wikimedia Commons) · "
        "aucune donnée saisie n'est transmise à un serveur externe."
        "</div>",
        unsafe_allow_html=True,
    )


def render_experimental_note() -> None:
    """Encart d'honnêteté scientifique (utilisé sur la page Résultat)."""
    st.markdown(
        "<div class='sr-note'><strong>Statut expérimental.</strong> "
        + config.EXPERIMENTAL_DETAIL
        + "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# État de session
# ---------------------------------------------------------------------------

def init_state() -> None:
    """Initialise les valeurs par défaut du formulaire (une seule fois)."""
    from . import geo  # import différé : évite le coût au chargement du module

    for key, value in FORM_KEYS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.get("sr_quartier") in (None, ""):
        quartier, _ = geo.nearest_quartier(
            float(st.session_state["sr_lat"]),
            float(st.session_state["sr_lon"]),
        )
        st.session_state["sr_quartier"] = quartier


def set_location(latitude: float, longitude: float, quartier: str | None = None) -> None:
    """Écrit une localisation dans l'état de session (depuis une carte)."""
    st.session_state["sr_lat"] = float(latitude)
    st.session_state["sr_lon"] = float(longitude)
    if quartier is None:
        from . import geo

        quartier, _ = geo.nearest_quartier(float(latitude), float(longitude))
    st.session_state["sr_quartier"] = quartier


def listing_from_state() -> config.ListingInput:
    """Construit l'entrée de prédiction à partir des valeurs du formulaire."""
    bathroom = st.session_state.get("sr_bathroom")
    return config.ListingInput(
        accommodates=int(st.session_state["sr_accommodates"]),
        latitude=float(st.session_state["sr_lat"]),
        longitude=float(st.session_state["sr_lon"]),
        bedrooms=float(st.session_state["sr_bedrooms"]),
        beds=float(st.session_state["sr_beds"]),
        bathroom_count=None if bathroom is None else float(bathroom),
        minimum_nights=float(st.session_state["sr_min_nights"]),
        maximum_nights=float(st.session_state["sr_max_nights"]),
        neighbourhood_cleansed=str(st.session_state["sr_quartier"]),
        property_type=str(st.session_state["sr_property_type"]),
        room_type=str(st.session_state["sr_room_type"]),
        description=str(st.session_state.get("sr_description") or ""),
    )
