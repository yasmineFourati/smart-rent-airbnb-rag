"""Page 2 — Résultat : prix estimé, résumé de l'annonce et carte."""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from src import config, formatting, geo, ui  # noqa: E402
from src.map import build_paris_map  # noqa: E402


def _goto(page_key: str) -> None:
    pages = st.session_state.get("_sr_pages") or {}
    target = pages.get(page_key)
    if target is None:
        st.switch_page(f"pages/{page_key}.py")
        return
    try:
        st.switch_page(target)
    except Exception:
        st.page_link(f"pages/{page_key}.py", label="Continuer", icon="🏠")


def _summary_table(prediction: dict) -> str:
    item = prediction["item"]
    quartier_effectif = prediction["quartier_effectif"]
    quartier_saisi = prediction["quartier_saisi"]

    quartier_label = html.escape(quartier_effectif)
    if quartier_saisi != quartier_effectif:
        quartier_label += (
            f" <span style='color:#717171'>(saisi : "
            f"{html.escape(quartier_saisi)})</span>"
        )

    rows = [
        ("Quartier retenu", quartier_label),
        ("Coordonnées", f"{item.latitude:.5f}, {item.longitude:.5f}"),
        ("Voyageurs", str(int(item.accommodates))),
        ("Chambres", f"{item.bedrooms:g}"),
        ("Lits", f"{item.beds:g}"),
        ("Salles de bain",
         "non renseignée (médiane appliquée)"
         if item.bathroom_count is None else f"{item.bathroom_count:g}"),
        ("Type de bien", html.escape(item.property_type)),
        ("Type de chambre", html.escape(item.room_type)),
        ("Séjour minimum", f"{item.minimum_nights:g} nuit(s)"),
        ("Séjour maximum", f"{item.maximum_nights:g} nuit(s)"),
        ("Description",
         f"{prediction['description_length']} caractères · "
         f"{prediction['tfidf_nonzero']} termes actifs"
         if not prediction["description_empty"]
         else "aucune description (74 caractéristiques tabulaires seules)"),
        ("Vecteur de fusion",
         f"{prediction['tabular_dim']} tabulaires + "
         f"{prediction['svd_dim']} composantes de texte = "
         f"<b>{prediction['total_dim']} caractéristiques</b>"),
    ]

    body = "".join(
        f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in rows
    )
    return f"<table class='sr-card'>{body}</table>"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

ui.render_header(
    "Résultat de l'estimation",
    "Prix par nuitée estimé par le modèle <b>D200__HGB</b> à partir des "
    "informations saisies.",
)

prediction = st.session_state.get("sr_prediction")

if not prediction:
    st.markdown(
        "<div class='sr-note'><strong>Aucune estimation en cours.</strong> "
        "Renseignez d'abord les caractéristiques de votre annonce, puis "
        "cliquez sur « Estimer mon prix ».</div>",
        unsafe_allow_html=True,
    )
    if st.button("Accéder au formulaire", type="primary"):
        _goto("estimation")
    st.stop()

notice = prediction.get("notice")
if notice:
    st.info(notice)

# --- prix principal ----------------------------------------------------------
st.markdown(
    "<div class='sr-price'>"
    f"<div class='sr-price-value'>{prediction['formatting']}</div>"
    "<div class='sr-price-unit'>par nuitée · estimation indicative "
    "(sans intervalle de confiance)</div>"
    "</div>",
    unsafe_allow_html=True,
)

# --- indicateurs -------------------------------------------------------------
quartier_stats = prediction.get("quartier_stats") or {}
kpi = st.columns(4)
with kpi[0]:
    st.markdown(
        "<div class='sr-kpi'><div class='sr-kpi-label'>Erreur moyenne "
        "(validation)</div><div class='sr-kpi-value'>"
        f"{formatting.format_price(config.VALIDATION_MAE)}</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("MAE mesurée sur 6 036 annonces de validation.")
with kpi[1]:
    st.markdown(
        "<div class='sr-kpi'><div class='sr-kpi-label'>R² de validation</div>"
        f"<div class='sr-kpi-value'>"
        f"{formatting.format_number(config.VALIDATION_R2, 3)}</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("Variance expliquée : inférieure à 50 %.")
with kpi[2]:
    mean_price = quartier_stats.get("mean_price")
    st.markdown(
        "<div class='sr-kpi'><div class='sr-kpi-label'>Prix moyen du "
        "quartier</div><div class='sr-kpi-value'>"
        + (formatting.format_price(mean_price) if mean_price else "—")
        + "</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("Moyenne réelle des annonces du quartier.")
with kpi[3]:
    st.markdown(
        "<div class='sr-kpi'><div class='sr-kpi-label'>Annonces du "
        "quartier</div><div class='sr-kpi-value'>"
        + (
            formatting.format_count(quartier_stats["n_listings"])
            if quartier_stats.get("n_listings")
            else "—"
        )
        + "</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("Effectif observé dans le jeu de données.")

# --- résumé + carte ----------------------------------------------------------
summary_column, map_column = st.columns([5, 6], gap="large")

with summary_column:
    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>✓</span>Votre annonce</div>",
        unsafe_allow_html=True,
    )
    st.markdown(_summary_table(prediction), unsafe_allow_html=True)

with map_column:
    st.markdown(
        "<div class='sr-section-title'>"
        "<span class='sr-section-index'>◎</span>Localisation</div>",
        unsafe_allow_html=True,
    )
    item = prediction["item"]
    st_folium(
        build_paris_map(
            selected_quartier=prediction["quartier_effectif"],
            listing=(item.latitude, item.longitude),
            price=prediction["price"],
        ),
        key="sr_result_map",
        height=430,
        use_container_width=True,
        returned_objects=[],
    )

# --- avertissements éventuels ------------------------------------------------
for message in prediction.get("warnings") or []:
    st.warning(message)

# --- honnêteté scientifique --------------------------------------------------
ui.render_experimental_note()

st.markdown(
    "<div class='sr-quote'>"
    "<b>Comment lire ce chiffre ?</b> Sur le jeu de validation, l'écart moyen "
    "absolu entre le prix estimé et le prix observé est de "
    f"<b>{formatting.format_price(config.VALIDATION_MAE)}</b> (RMSE "
    f"{formatting.format_price(config.VALIDATION_RMSE)}, biais moyen "
    f"{formatting.format_price(abs(config.VALIDATION_BIAS))} de sous-estimation). "
    "L'écart sur votre annonce spécifique peut être plus faible ou plus "
    "important : le modèle n'a pas vu votre historique, qui n'existe pas encore."
    "</div>",
    unsafe_allow_html=True,
)

# --- actions -----------------------------------------------------------------
actions = st.columns(2)
with actions[0]:
    if st.button("Modifier mon annonce", type="secondary"):
        _goto("estimation")
with actions[1]:
    if st.button("Explorer la carte de Paris", type="secondary"):
        _goto("carte")
