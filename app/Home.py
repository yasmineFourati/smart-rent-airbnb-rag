"""SmartRent Cold-Start — point d'entrée de l'application Streamlit.

Ce fichier joue le rôle de routeur (API ``st.navigation``) : il définit les
quatre pages de l'application, injecte le thème commun et exécute la page
sélectionnée. La feuille de style et le pied de page sont rendus ici afin
d'être présents sur toutes les pages.

Lancement :
    .venv-gpu\\Scripts\\python.exe -m streamlit run app\\Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="SmartRent Cold-Start · Estimation Airbnb Paris",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src import ui  # noqa: E402

ui.inject_theme()

# --- barre latérale ----------------------------------------------------------
with st.sidebar:
    ui.render_logo(width=92)
    st.markdown("### SmartRent Cold-Start")
    st.markdown(
        "<div class='sr-legal'>Estimation du prix d'une nuitée pour un "
        "hôte Airbnb <b>à Paris</b>, en contexte <i>cold-start</i> "
        "(aucun historique d'hôte utilisé).</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        "<div class='sr-legal'><b>Modèle</b> : D200__HGB — Early Fusion "
        "(74 caractéristiques tabulaires + 200 composantes de texte = 274)."
        "<br><b>Statut</b> : expérimental, évaluation finale en attente."
        "</div>",
        unsafe_allow_html=True,
    )

# --- navigation --------------------------------------------------------------
PAGES = {
    "estimation": st.Page(
        "pages/estimation.py",
        title="Accueil & Estimation",
        icon="🏠",
        default=True,
        help="Formulaire d'estimation : localisation, capacité, caractéristiques, "
             "conditions de réservation et description.",
    ),
    "resultat": st.Page(
        "pages/resultat.py",
        title="Résultat",
        icon="💰",
        help="Prix estimé par nuitée, résumé de l'annonce et carte de "
             "localisation.",
    ),
    "carte": st.Page(
        "pages/carte.py",
        title="Carte de Paris",
        icon="🗺️",
        help="Carte interactive des 20 quartiers : prix moyens observés, "
             "sélection de la localisation.",
    ),
    "smartrent_ai_assistant": st.Page(
        "pages/smartrent_ai_assistant.py",
        title="SmartRent AI Assistant",
        icon="💬",
        help="Assistant conversationnel d'explication et d'analyse du marché "
             "locatif Airbnb parisien : prix prédit, annonces comparables, "
             "statistiques, documentation. Français · anglais · arabe.",
    ),
    "apropos": st.Page(
        "pages/apropos.py",
        title="À propos",
        icon="ℹ️",
        help="Problème cold-start, méthode Early Fusion, métriques de "
             "validation et limites scientifiques.",
    ),
}

# Les objets Page sont conservés en session : les pages les utilisent pour
# naviguer de façon fiable (st.switch_page accepte un objet Page).
st.session_state["_sr_pages"] = PAGES

navigation = st.navigation(list(PAGES.values()))
navigation.run()

# --- pied de page commun -----------------------------------------------------
ui.render_footer()
