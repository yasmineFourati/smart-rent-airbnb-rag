"""Inférence de bout en bout — reproduction stricte du Notebook 09.

Chaîne (aucun ``fit()`` à l'inférence) :

1. ``hgb_tabular_preprocessor.transform``            → 74 caractéristiques
2. ``tfidf_description_vectorizer.transform``        → 88 959 termes creux
3. ``svd_description_200.transform``                 → 200 composantes
4. ``np.concatenate([tabulaire, texte])``            → 274 colonnes (float64)
5. ``D200__HGB.predict``                             → prix estimé

Point technique vérifié : le tabulaire doit rester en ``float64``. Une
conversion en ``float32`` modifie l'arbre de décision sur 7 annonces de
validation sur 6 036 ; ``np.concatenate`` produit le dtype ``float64`` exactement
comme dans le notebook. Ce point est couvert par ``tests/test_inference.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .artifacts import Artifacts, get_artifacts
from .config import EXPECTED_TOTAL_DIM, ListingInput
from .tabular import build_tabular_frame
from .text import prepare_description


class InferenceError(RuntimeError):
    """Erreur de préparation ou de contrôle de la matrice de fusion."""


@dataclass(frozen=True)
class PredictionResult:
    """Résultat d'une estimation, avec les contrôles de dimension associés."""

    price: float
    tabular_dim: int
    svd_dim: int
    total_dim: int
    tfidf_nonzero: int
    description_length: int
    description_empty: bool


def transform_description(description_nlp: str, artifacts: Artifacts) -> np.ndarray:
    """``description_nlp`` → 200 composantes SVD (float32), sans réentraînement."""
    matrix = artifacts.vectorizer.transform([description_nlp])
    components = artifacts.svd.transform(matrix)
    return np.asarray(components, dtype=np.float32)


def build_feature_matrix(
    item: ListingInput,
    artifacts: Artifacts,
) -> tuple[np.ndarray, dict[str, int]]:
    """Construit la matrice de fusion 274 colonnes (tabulaire float64 + SVD float32)."""

    frame = build_tabular_frame(item)
    tabular = artifacts.preprocessor.transform(frame)          # float64, 74 colonnes

    description_nlp = prepare_description(item.description)
    tfidf = artifacts.vectorizer.transform([description_nlp])
    svd = artifacts.svd.transform(tfidf)                       # float32, 200 colonnes

    # Aucun astype(float32) : la promotion float64 + float32 -> float64 est
    # exactement celle du Notebook 09 (np.concatenate).
    fused = np.concatenate(
        [np.asarray(tabular), np.asarray(svd)],
        axis=1,
    )

    if fused.ndim != 2 or fused.shape[1] != EXPECTED_TOTAL_DIM:
        raise InferenceError(
            f"Matrice de fusion de forme {fused.shape}, "
            f"attendu (*, {EXPECTED_TOTAL_DIM})."
        )

    meta = {
        "tabular_dim": int(tabular.shape[1]),
        "svd_dim": int(svd.shape[1]),
        "total_dim": int(fused.shape[1]),
        "tfidf_nonzero": int(np.count_nonzero(tfidf.toarray())),
        "description_length": len(description_nlp),
    }
    return fused, meta


def predict_nightly_price(
    item: ListingInput,
    artifacts: Artifacts | None = None,
) -> PredictionResult:
    """Estime le prix par nuitée (EUR) pour une annonce donnée."""
    arts = artifacts if artifacts is not None else get_artifacts()

    matrix, meta = build_feature_matrix(item, arts)
    price = float(arts.model.predict(matrix)[0])

    if not np.isfinite(price):
        raise InferenceError("Le modèle a renvoyé une valeur non finie.")

    return PredictionResult(
        price=price,
        tabular_dim=meta["tabular_dim"],
        svd_dim=meta["svd_dim"],
        total_dim=meta["total_dim"],
        tfidf_nonzero=meta["tfidf_nonzero"],
        description_length=meta["description_length"],
        description_empty=meta["description_length"] == 0,
    )
