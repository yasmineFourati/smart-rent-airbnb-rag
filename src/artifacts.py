"""Chargement en lecture seule des quatre artefacts du modèle D200__HGB.

Aucun ``fit()`` n'est jamais appelé ici : les objets chargés sont utilisés
uniquement en ``transform`` / ``predict``. Le chargement est mis en cache par
Streamlit (``@st.cache_resource``) afin d'être effectué une seule fois par
processus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib

from . import config


class ArtifactError(RuntimeError):
    """Erreur de chargement ou de contrôle de compatibilité des artefacts."""


@dataclass(frozen=True)
class Artifacts:
    """Les quatre artefacts nécessaires à l'inférence, déjà contrôlés."""

    preprocessor: Any
    vectorizer: Any
    svd: Any
    model: Any

    # -- contrôles de dimension ------------------------------------------------
    @property
    def tabular_dim(self) -> int:
        return len(self.preprocessor.get_feature_names_out())

    @property
    def vocab_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    @property
    def svd_dim(self) -> int:
        return int(self.svd.n_components)

    @property
    def model_dim(self) -> int:
        return int(self.model.n_features_in_)

    @property
    def total_dim(self) -> int:
        return self.tabular_dim + self.svd_dim

    def known_categories(self, feature: str) -> list[str]:
        """Catégories réellement vues à l'entraînement pour une variable.

        Permet de proposer dans l'interface uniquement des valeurs connues du
        modèle (les valeurs inconnues seraient ignorées par le one-hot).
        """
        index = config.CATEGORICAL_FEATURES.index(feature)
        encoder = self.preprocessor.named_transformers_["categorical"].named_steps[
            "onehot"
        ]
        return [str(v) for v in encoder.categories_[index]]

    def quartiers(self) -> list[str]:
        return self.known_categories("neighbourhood_cleansed")

    def property_types(self) -> list[str]:
        return self.known_categories("property_type")

    def room_types(self) -> list[str]:
        return self.known_categories("room_type")


def load_artifacts() -> Artifacts:
    """Charge et contrôle les artefacts (lecture seule, aucun entraînement)."""

    missing = [str(p) for p in config.REQUIRED_ARTIFACTS if not p.exists()]
    if missing:
        raise ArtifactError(
            "Artefacts introuvables :\n- " + "\n- ".join(missing)
        )

    try:
        preprocessor = joblib.load(config.PATH_TABULAR_PREPROCESSOR)
        vectorizer = joblib.load(config.PATH_TFIDF)
        svd = joblib.load(config.PATH_SVD)
        model = joblib.load(config.PATH_MODEL)
    except Exception as exc:  # pragma: no cover - message utilisateur
        raise ArtifactError(f"Impossible de charger les artefacts : {exc}") from exc

    artifacts = Artifacts(
        preprocessor=preprocessor,
        vectorizer=vectorizer,
        svd=svd,
        model=model,
    )

    # -- contrôles de compatibilité -------------------------------------------
    if artifacts.tabular_dim != config.EXPECTED_TABULAR_DIM:
        raise ArtifactError(
            f"Le préprocesseur produit {artifacts.tabular_dim} caractéristiques "
            f"au lieu de {config.EXPECTED_TABULAR_DIM}."
        )
    if artifacts.svd_dim != config.EXPECTED_SVD_DIM:
        raise ArtifactError(
            f"Le SVD produit {artifacts.svd_dim} composantes au lieu de "
            f"{config.EXPECTED_SVD_DIM}."
        )
    if artifacts.total_dim != config.EXPECTED_TOTAL_DIM:
        raise ArtifactError(
            f"Fusion {artifacts.tabular_dim}+{artifacts.svd_dim} = "
            f"{artifacts.total_dim} au lieu de {config.EXPECTED_TOTAL_DIM}."
        )
    if artifacts.model_dim != config.EXPECTED_TOTAL_DIM:
        raise ArtifactError(
            f"Le modèle attend {artifacts.model_dim} caractéristiques au lieu de "
            f"{config.EXPECTED_TOTAL_DIM}."
        )
    if artifacts.vocab_size != config.EXPECTED_VOCAB_SIZE:
        raise ArtifactError(
            f"Le vocabulaire TF-IDF compte {artifacts.vocab_size} termes au lieu "
            f"de {config.EXPECTED_VOCAB_SIZE}."
        )

    return artifacts


# ---------------------------------------------------------------------------
# Cache Streamlit : un seul chargement par processus
# ---------------------------------------------------------------------------

try:
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _load_artifacts_cached() -> Artifacts:
        return load_artifacts()

except Exception:  # pragma: no cover - Streamlit indisponible (tests hors runtime)

    def _load_artifacts_cached() -> Artifacts:  # type: ignore[misc]
        return load_artifacts()


def get_artifacts() -> Artifacts:
    """Point d'entrée de l'interface : artefacts chargés une seule fois."""
    return _load_artifacts_cached()
