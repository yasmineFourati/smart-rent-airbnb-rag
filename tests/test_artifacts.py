"""Chargement et contrôle de compatibilité des quatre artefacts (lecture seule)."""

from __future__ import annotations

import joblib
import pytest

from src import config
from src.artifacts import ArtifactError, load_artifacts


def test_all_artifacts_exist():
    missing = [str(p) for p in config.REQUIRED_ARTIFACTS if not p.exists()]
    assert not missing, f"Artefacts manquants : {missing}"


def test_load_and_dimensions(artifacts):
    assert artifacts.tabular_dim == 74
    assert artifacts.svd_dim == 200
    assert artifacts.total_dim == 274
    assert artifacts.vocab_size == 88959
    assert artifacts.model_dim == 274


def test_expected_order_of_dimensions(artifacts):
    """74 + 200 = 274 et le modèle attend exactement 274."""
    assert artifacts.tabular_dim + artifacts.svd_dim == artifacts.model_dim


def test_model_is_the_expected_one(artifacts):
    model = artifacts.model
    assert type(model).__name__ == "HistGradientBoostingRegressor"
    params = model.get_params()
    assert params["max_iter"] == 200
    assert params["learning_rate"] == 0.1
    assert params["random_state"] == 42


def test_svd_is_the_expected_one(artifacts):
    svd = artifacts.svd
    assert type(svd).__name__ == "TruncatedSVD"
    assert svd.components_.shape == (200, 88959)


def test_no_fit_was_performed(artifacts, monkeypatch):
    """Aucun artefact ne doit être réajusté par l'application."""

    def fail(*args, **kwargs):  # pragma: no cover - doit rester inatteint
        raise AssertionError("Un fit() a été appelé pendant l'inférence.")

    for obj in (
        artifacts.preprocessor,
        artifacts.vectorizer,
        artifacts.svd,
        artifacts.model,
    ):
        monkeypatch.setattr(obj, "fit", fail, raising=False)
        monkeypatch.setattr(obj, "fit_transform", fail, raising=False)

    # Le chargement (déjà effectué par la fixture) n'a rien modifié.
    assert artifacts.model.n_iter_ == 83
    assert len(artifacts.vectorizer.vocabulary_) == 88959
    assert artifacts.svd.components_.shape == (200, 88959)


def test_loading_is_idempotent():
    """Le chargement ne modifie pas les empreintes des artefacts sur disque."""
    import hashlib

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    before = {p: digest(p) for p in config.REQUIRED_ARTIFACTS}
    load_artifacts()
    after = {p: digest(p) for p in config.REQUIRED_ARTIFACTS}
    assert before == after, "Un artefact a été réécrit pendant le chargement."


def test_known_categories(artifacts):
    quartiers = artifacts.quartiers()
    assert len(quartiers) == 20
    assert "Popincourt" in quartiers
    assert len(artifacts.property_types()) == 42
    assert artifacts.room_types() == [
        "Entire home/apt",
        "Private room",
        "Shared room",
    ]


def test_missing_artifact_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PATH_MODEL", tmp_path / "inexistant.joblib")
    with pytest.raises(ArtifactError):
        load_artifacts()


def test_preprocessor_contains_no_estimator_leakage(artifacts):
    """Le préprocesseur attendu n'utilise que des transformations figées."""
    names = [t[0] for t in artifacts.preprocessor.transformers_]
    assert names == [
        "numeric",
        "bathroom_missing_indicator",
        "categorical",
    ]
    numeric = artifacts.preprocessor.named_transformers_["numeric"]
    assert [step for step, _ in numeric.steps] == ["imputer"]
    imputer = numeric.steps[0][1]
    assert type(imputer).__name__ == "SimpleImputer"
    assert imputer.strategy == "median"

    categorical = artifacts.preprocessor.named_transformers_["categorical"]
    assert [step for step, _ in categorical.steps] == ["imputer", "onehot"]
    encoder = categorical.named_steps["onehot"]
    assert encoder.handle_unknown == "ignore"
    assert encoder.sparse_output is False


def test_artifacts_reloadable_by_joblib():
    """Contrôle indépendant : rechargement direct via joblib."""
    model = joblib.load(config.PATH_MODEL)
    assert model.n_features_in_ == 274
