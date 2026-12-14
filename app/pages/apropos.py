"""Page 4 — À propos : problématique cold-start, méthode, résultats, limites."""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src import formatting, ui  # noqa: E402

# Source : artifacts/multimodal_early_fusion/notebook09/validation_metrics.csv
# Jeu de validation : 6 036 annonces (train : 28 242). Le jeu test (6 048)
# n'a pas été évalué.
COMPARISON_ROWS = [
    ("D200__HGB <b>(modèle retenu)</b>", 110.546058, 269.590866, 0.470956, -6.203291),
    ("B0_TABULAR HGB (sans texte)", 111.774297, 263.352609, 0.495156, -3.009868),
    ("F200 HGB (texte + titre)", 111.387672, 268.671934, 0.474556, -5.985788),
    ("D200 Ridge (régression linéaire)", 127.031930, 280.929953, 0.425516, -4.503220),
]


def _section(title: str, index: str) -> None:
    st.markdown(
        f"<div class='sr-section-title'>"
        f"<span class='sr-section-index'>{index}</span>{title}</div>",
        unsafe_allow_html=True,
    )


def _comparison_table() -> str:
    header = (
        "<tr><th>Configuration</th><th>MAE (€)</th><th>RMSE (€)</th>"
        "<th>R²</th><th>Biais (€)</th></tr>"
    )
    body = "".join(
        "<tr>"
        f"<td>{name}</td>"
        f"<td>{formatting.format_number(mae)}</td>"
        f"<td>{formatting.format_number(rmse)}</td>"
        f"<td>{formatting.format_number(r2, 3)}</td>"
        f"<td>{formatting.format_number(bias)}</td>"
        "</tr>"
        for name, mae, rmse, r2, bias in COMPARISON_ROWS
    )
    return f"<table class='sr-card'>{header}{body}</table>"


ui.render_header(
    "À propos",
    "Problématique, méthode, résultats de validation et limites scientifiques "
    "du modèle utilisé par l'application.",
)

# ---------------------------------------------------------------------------
# 1. Le problème cold-start
# ---------------------------------------------------------------------------

_section("Le problème du cold-start", "1")
st.markdown(
    """
Un hôte qui publie une annonce à Paris n'a **aucun historique** : pas d'ancienneté,
pas d'avis, pas de taux d'acceptation, pas de statut Superhost, pas de taux
d'occupation. Or ce sont précisément ces variables qui, sur les plateformes,
permettent d'estimer le prix praticable.

La question traitée ici est donc la suivante : **peut-on estimer un prix de
nuitée pour une annonce neuve à partir uniquement de ses caractéristiques
observables au moment de la publication** — capacité, type de logement,
localisation, conditions de réservation et description ?

Le jeu de données compte **40 326 annonces parisiennes**, réparties en
28 242 d'entraînement, 6 036 de validation et 6 048 de test.
"""
)

# ---------------------------------------------------------------------------
# 2. La méthode : Early Fusion
# ---------------------------------------------------------------------------

_section("La méthode : Early Fusion (fusion précoce)", "2")
st.markdown(
    """
Deux familles de variables sont calculées **séparément**, puis **concaténées
en une seule matrice** avant d'entraîner le régresseur — c'est la fusion
précoce, par opposition à une fusion tardive qui combinerait des prédictions
distinctes.
"""
)

flow = st.columns(4)
steps = [
    ("A", "Données tabulaires",
     "11 variables brutes (8 numériques + 3 catégorielles) → imputation par la "
     "médiane, indicateur de salle de bain manquante, one-hot encoding → "
     "<b>74 caractéristiques</b>."),
    ("B", "Description textuelle",
     "Nettoyage (blocs légaux, URL, e-mails, séparateurs) → TF-IDF "
     "(min_df = 2, unigrammes + bigrammes, 88 959 termes) → "
     "<b>TruncatedSVD à 200 composantes</b>."),
    ("C", "Fusion",
     "Concaténation <b>74 + 200 = 274 colonnes</b>, contrôle de dimension "
     "avant toute prédiction."),
    ("D", "Régresseur",
     "<b>HistGradientBoostingRegressor</b> (200 itérations, taux d'apprentissage "
     "0,1, 31 feuilles, aléatoire 42) entraîné sur les 28 242 annonces "
     "d'entraînement."),
]
for (letter, title, body), column in zip(steps, flow):
    with column:
        st.markdown(
            f"<div class='sr-kpi'><div class='sr-kpi-label'>Étape {letter}</div>"
            f"<div class='sr-kpi-value' style='font-size:1rem'>{title}</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"<div class='sr-legal'>{body}</div>", unsafe_allow_html=True)

st.markdown(
    """
**Aucune régression du titre** : la configuration retenue (D200) n'utilise que
la description. Le titre (`name_clean`) n'est pas envoyé au modèle — c'est
pourquoi l'application ne comporte pas de champ titre.

**Aucun réentraînement** à l'exécution : l'application ne fait que charger les
quatre artefacts entraînés (préprocesseur, TF-IDF, SVD, modèle) et appliquer
`transform` puis `predict`.
"""
)

# ---------------------------------------------------------------------------
# 3. Résultats de validation
# ---------------------------------------------------------------------------

_section("Résultats sur le jeu de validation", "3")
st.markdown(_comparison_table(), unsafe_allow_html=True)
st.markdown(
    """
Sur les **20 configurations** testées dans le Notebook 09, le modèle retenu
obtient la **meilleure erreur moyenne absolue** (110,55 €). En revanche, son
**R² (0,471) reste inférieur à celui du modèle tabulaire seul (0,495)** : le
texte apporte un gain réel mais modeste sur la MAE, sans améliorer la variance
expliquée. C'est une limite à connaître, pas un argument de vente.

Ces chiffres portent uniquement sur le jeu de **validation**. L'évaluation sur
le jeu de **test (6 048 annonces)**, qui reste intact, n'a pas été réalisée.
"""
)

# ---------------------------------------------------------------------------
# 4. Fiche du modèle
# ---------------------------------------------------------------------------

_section("Fiche du modèle", "4")
st.markdown(formatting.model_card_html(), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 5. Limites scientifiques
# ---------------------------------------------------------------------------

_section("Limites scientifiques", "5")
st.markdown(formatting.scientific_limits_html(), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 6. Provenance des ressources
# ---------------------------------------------------------------------------

_section("Provenance des ressources", "6")
st.markdown(
    """
- **Modèle et artefacts** : Notebook 09 du projet SmartRent Cold-Start
  (`artifacts/multimodal_early_fusion/notebook09/`), entraînés le 10 décembre 2026.
- **Données** : annonces Airbnb publiques de Paris (jeu de données du projet,
  40 326 lignes), ouvertes en lecture seule par l'application.
- **Frontières des arrondissements** : Open Data Paris, jeu « arrondissements »
  (fichier GeoJSON embarqué, aucune clé d'accès).
- **Centroïdes et prix moyens** : calculés par quartier sur l'ensemble du jeu de
  données (`scripts/build_app_assets.py`).
- **Logo** : logo officiel Airbnb « Bélo », Wikimedia Commons.
- **Fond de plan** : OpenStreetMap (aucune clé privée).

Aucune donnée saisie dans le formulaire n'est transmise à un serveur externe :
l'inférence est effectuée localement.
"""
)

ui.render_experimental_note()
