"""Configuration centrale de l'application SmartRent Cold-Start.

Toutes les constantes (chemins d'artefacts, listes de variables, bornes
d'observation, mentions d'honnêteté scientifique) sont définies ici une seule
fois. Ce module ne dépend ni de Streamlit ni de Folium : il est importable par
les tests comme par l'interface.

IMPORTANT : l'ordre de ``TABULAR_FEATURES`` doit rester strictement identique à
celui utilisé pour ajuster ``hgb_tabular_preprocessor.joblib`` dans le
Notebook 09 (8 variables numériques puis 3 variables catégorielles).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Arborescence
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
ASSETS_DIR = APP_DIR / "assets"
PAGES_DIR = APP_DIR / "pages"

PATH_LOGO_SVG = ASSETS_DIR / "airbnb_logo.svg"
PATH_LOGO_PNG = ASSETS_DIR / "airbnb_logo.png"
PATH_GEOJSON = ASSETS_DIR / "paris_arrondissements.geojson"
PATH_CENTROIDS = ASSETS_DIR / "quartier_centroids.csv"

# ---------------------------------------------------------------------------
# Artefacts du modèle candidat D200__HGB (Early Fusion Notebook 09)
# ---------------------------------------------------------------------------

_MODELS_DIR = ROOT / "artifacts" / "multimodal_early_fusion" / "notebook09" / "models"

PATH_MODEL = _MODELS_DIR / "D200__HGB.joblib"
PATH_TABULAR_PREPROCESSOR = _MODELS_DIR / "hgb_tabular_preprocessor.joblib"
PATH_TFIDF = (
    ROOT / "artifacts" / "tfidf_campaign" / "run_20261210_152607_438156"
    / "tfidf_description_vectorizer.joblib"
)
PATH_SVD = (
    ROOT / "artifacts" / "svd_campaign" / "run_20261210_153126"
    / "svd_description_200.joblib"
)

REQUIRED_ARTIFACTS = (
    PATH_MODEL,
    PATH_TABULAR_PREPROCESSOR,
    PATH_TFIDF,
    PATH_SVD,
)

# ---------------------------------------------------------------------------
# Schéma des données (identique au Notebook 09)
# ---------------------------------------------------------------------------

NUMERIC_FEATURES: list[str] = [
    "accommodates",
    "latitude",
    "longitude",
    "bedrooms",
    "beds",
    "bathroom_count",
    "minimum_nights",
    "maximum_nights",
]

CATEGORICAL_FEATURES: list[str] = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]

TABULAR_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Dtypes attendus lors de la construction de la ligne unique.
NUMERIC_DTYPES: dict[str, str] = {
    "accommodates": "int64",
    "latitude": "float64",
    "longitude": "float64",
    "bedrooms": "float64",
    "beds": "float64",
    "bathroom_count": "float64",
    "minimum_nights": "float64",
    "maximum_nights": "float64",
}

EXPECTED_TABULAR_DIM = 74
EXPECTED_SVD_DIM = 200
EXPECTED_TOTAL_DIM = EXPECTED_TABULAR_DIM + EXPECTED_SVD_DIM  # 274
EXPECTED_VOCAB_SIZE = 88959

# ---------------------------------------------------------------------------
# Bornes d'observation du jeu de données (40 326 annonces Paris, lecture seule)
# Utilisées pour la validation de saisie : au-delà, le modèle extrapolerait.
# ---------------------------------------------------------------------------

LAT_MIN, LAT_MAX = 48.81609, 48.90159
LON_MIN, LON_MAX = 2.2298957, 2.46838

# Marge tolérée autour des bornes d'observation (avec message d'avertissement).
LAT_SOFT_MIN, LAT_SOFT_MAX = 48.80, 48.92
LON_SOFT_MIN, LON_SOFT_MAX = 2.21, 2.49

ACCOMMODATES_MIN, ACCOMMODATES_MAX = 1, 16
BEDROOMS_MIN, BEDROOMS_MAX = 0.0, 11.0
BEDS_MIN, BEDS_MAX = 1.0, 18.0
BATHROOM_MIN, BATHROOM_MAX = 0.0, 10.0
MIN_NIGHTS_MIN, MIN_NIGHTS_MAX = 1.0, 365.0
MAX_NIGHTS_MIN, MAX_NIGHTS_MAX = 1.0, 3000.0

# Center of Paris (fallback carte)
PARIS_CENTER = (48.8566, 2.3522)
PARIS_ZOOM = 12

# ---------------------------------------------------------------------------
# Résultats de validation documentés (validation_metrics.csv, Notebook 09)
# Jeu de validation : 6 036 annonces. Évaluation finale sur le jeu test
# (6 048 annonces) NON RÉALISÉE à ce stade.
# ---------------------------------------------------------------------------

VALIDATION_N = 6036
VALIDATION_MAE = 110.546058
VALIDATION_RMSE = 269.590866
VALIDATION_R2 = 0.470956
VALIDATION_BIAS = -6.203291

# Référence du modèle tabulaire seul (B0_TABULAR / HGB) pour comparaison honnête.
BASELINE_MAE = 111.774297
BASELINE_R2 = 0.495156

MODEL_CARD = {
    "nom": "D200__HGB",
    "regresseur": "HistGradientBoostingRegressor",
    "fusion": "Early Fusion (concaténation tabulaire + texte)",
    "caracteristiques": "74 tabulaires + 200 composantes SVD = 274",
    "entrainement": "28 242 annonces (jeu d'entraînement)",
    "validation": "6 036 annonces (jeu de validation)",
    "test_final": "6 048 annonces — évaluation NON réalisée",
}

# ---------------------------------------------------------------------------
# Mention d'honnêteté scientifique (affichée discrètement mais visiblement)
# ---------------------------------------------------------------------------

EXPERIMENTAL_SHORT = (
    "Modèle expérimental — estimation indicative, évaluation finale en attente."
)

EXPERIMENTAL_DETAIL = (
    "Ce modèle est expérimental. Les métriques citées proviennent du jeu de "
    "validation (6 036 annonces) ; l'évaluation finale sur le jeu de test "
    "(6 048 annonces) n'a pas encore été réalisée. La valeur affichée est une "
    "estimation indicative, sans intervalle de confiance, et ne constitue pas "
    "un conseil tarifaire."
)

SCIENTIFIC_LIMITS: list[str] = [
    "Évaluation finale sur le jeu de test (6 048 annonces) non réalisée à ce "
    "jour : seules les métriques de validation (6 036 annonces) sont "
    "disponibles.",
    "R² de validation = 0,471 : le modèle explique moins de la moitié de la "
    "variance des prix. La MAE de 110,55 € reste élevée face à un prix moyen "
    "de 301,65 €.",
    "Le modèle complet (D200__HGB) obtient la meilleure MAE des 20 "
    "configurations testées (110,55 € contre 111,77 € pour le tabulaire seul), "
    "mais un R² légèrement inférieur au modèle tabulaire seul (0,471 contre "
    "0,495) : l'apport du texte est réel mais modeste.",
    "Biais moyen de −6,20 € : le modèle sous-estime légèrement les prix.",
    "Absence totale d'historique d'hôte (ancienneté, avis, statut Superhost, "
    "taux d'occupation) : c'est précisément la contrainte du cold-start.",
    "Données d'entraînement : annonces Paris uniquement ; toute estimation "
    "hors de Paris serait une extrapolation non validée.",
    "Le texte n'est utilisé que via la description ; le titre de l'annonce "
    "(name_clean) n'est pas consommé par ce modèle.",
    "Aucun intervalle de confiance n'est fourni : le modèle est une "
    "régression ponctuelle sans quantification d'incertitude.",
]

# ---------------------------------------------------------------------------
# Entrée de test de référence (jeu de VALIDATION — jamais le jeu test final)
# ---------------------------------------------------------------------------

TEST_ENTRY_ID = "12452"
TEST_ENTRY: dict[str, object] = {
    "accommodates": 4,
    "latitude": 48.86159,
    "longitude": 2.37952,
    "neighbourhood_cleansed": "Popincourt",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
    "bedrooms": 2.0,
    "beds": 3.0,
    "bathroom_count": 1.0,
    "minimum_nights": 1.0,
    "maximum_nights": 21.0,
    # description telle que stockée dans description_clean / description_nlp
    # (identiques pour cette annonce). Prix réel : 724,00 €.
    "description": (
        "You will spend a pleasant stay in this bright and spacious apartment "
        "located near Place de la Bastille in Paris. Entirely equipped, you "
        "will have 1 double bed and 1 bunk bed at your disposal. Washing "
        "machine, ironing set and hair dryer are also included. Linens and "
        "towels will be provided. For more information, kindly read the "
        "detailed description below. :)"
    ),
}

# Prédiction de l'artefact de validation pour TEST_ENTRY_ID (ne pas modifier :
# sert de référence dans tests/test_inference.py).
TEST_ENTRY_EXPECTED_PREDICTION = 264.4043431317544
TEST_ENTRY_TRUE_PRICE = 724.0


# ---------------------------------------------------------------------------
# Structure d'entrée de l'estimation
# ---------------------------------------------------------------------------

@dataclass
class ListingInput:
    """Représentation d'une annonce saisie par l'hôte (11 champs + description).

    Le titre (``name_clean``) n'existe pas dans cette structure : le modèle
    D200 n'utilise que la description.
    """

    accommodates: int
    latitude: float
    longitude: float
    bedrooms: float
    beds: float
    bathroom_count: float | None
    minimum_nights: float
    maximum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str
    description: str = ""

    def tabular_values(self) -> dict[str, object]:
        """Valeurs dans l'ordre exact attendu par le préprocesseur."""
        return {
            "accommodates": int(self.accommodates),
            "latitude": float(self.latitude),
            "longitude": float(self.longitude),
            "bedrooms": float(self.bedrooms),
            "beds": float(self.beds),
            "bathroom_count": (
                float(self.bathroom_count)
                if self.bathroom_count is not None
                else float("nan")
            ),
            "minimum_nights": float(self.minimum_nights),
            "maximum_nights": float(self.maximum_nights),
            "neighbourhood_cleansed": str(self.neighbourhood_cleansed),
            "property_type": str(self.property_type),
            "room_type": str(self.room_type),
        }
