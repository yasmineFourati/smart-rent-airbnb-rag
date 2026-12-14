"""Fixtures partagées des tests SmartRent Cold-Start.

Le chemin racine du projet est ajouté à ``sys.path`` afin que ``src`` soit
importable depuis n'importe quel répertoire de lancement (pytest, IDE, CI).

Règles respectées :
- ouverture des datasets en **lecture seule** ;
- partition **validation uniquement** (le jeu test final n'est jamais utilisé
  pour ajuster ou régler l'interface) ;
- aucun entraînement, aucune écriture dans les datasets/notebooks/artefacts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.artifacts import load_artifacts  # noqa: E402

DATASET_CSV = (
    ROOT / "notebooks" / "data" / "processed"
    / "smartrent_eligible_with_description_nlp_v2.csv"
)
SPLITS_PARQUET = (
    ROOT / "notebooks" / "data" / "processed" / "modeling_splits"
    / "split_assignments.parquet"
)
VALIDATION_PREDICTIONS = (
    ROOT / "artifacts" / "multimodal_early_fusion" / "notebook09"
    / "validation_predictions" / "D200__HGB_predictions.csv"
)


@pytest.fixture(scope="session")
def artifacts():
    """Les quatre artefacts chargés une seule fois pour toute la session."""
    return load_artifacts()


@pytest.fixture(scope="session")
def dataset():
    """Jeu de données complet (lecture seule)."""
    pandas = pytest.importorskip("pandas")
    if not DATASET_CSV.exists():
        pytest.skip(f"Dataset absent : {DATASET_CSV}")
    return pandas.read_csv(
        DATASET_CSV, dtype={"id": "string"}, low_memory=False
    )


@pytest.fixture(scope="session")
def validation_ids():
    """Identifiants de la partition de validation (jamais la partition test)."""
    pandas = pytest.importorskip("pandas")
    if not SPLITS_PARQUET.exists():
        pytest.skip(f"Split absent : {SPLITS_PARQUET}")
    splits = pandas.read_parquet(SPLITS_PARQUET)
    return splits.loc[splits["partition"] == "validation", "id"].astype(str)


@pytest.fixture(scope="session")
def validation_predictions():
    """Prédiction de référence enregistrée par le Notebook 09 (validation)."""
    pandas = pytest.importorskip("pandas")
    if not VALIDATION_PREDICTIONS.exists():
        pytest.skip(f"Prédictions absentes : {VALIDATION_PREDICTIONS}")
    frame = pandas.read_csv(VALIDATION_PREDICTIONS)
    frame["id"] = frame["id"].astype(str)
    return frame
