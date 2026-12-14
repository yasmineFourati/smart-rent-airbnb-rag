"""Inférence de bout en bout : dimensions, reproduction des artefacts, robustesse."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.inference import (
    InferenceError,
    build_feature_matrix,
    predict_nightly_price,
    transform_description,
)
from src.tabular import build_tabular_frame


def _item(**overrides):
    values = dict(config.TEST_ENTRY)
    values.update(overrides)
    return config.ListingInput(**values)


# --- dimensions --------------------------------------------------------------

def test_feature_matrix_has_274_columns(artifacts):
    matrix, meta = build_feature_matrix(_item(), artifacts)
    assert matrix.shape == (1, 274)
    assert meta["tabular_dim"] == 74
    assert meta["svd_dim"] == 200
    assert meta["total_dim"] == 274


def test_tabular_block_keeps_float64(artifacts):
    """Point technique : le tabulaire doit rester en float64 (reproduction
    exacte du Notebook 09). Une conversion float32 modifierait la prédiction
    de 7 annonces de validation sur 6 036."""
    frame = build_tabular_frame(_item())
    tabular = artifacts.preprocessor.transform(frame)
    matrix, _ = build_feature_matrix(_item(), artifacts)
    assert tabular.dtype == np.float64
    assert matrix.dtype == np.float64
    # le bloc de texte reste en float32, comme après TruncatedSVD
    assert transform_description("texte", artifacts).dtype == np.float32


def test_wrong_dimension_is_caught(artifacts, monkeypatch):
    import src.inference as inference_module

    monkeypatch.setattr(inference_module, "EXPECTED_TOTAL_DIM", 999)
    with pytest.raises(InferenceError):
        build_feature_matrix(_item(), artifacts)


# --- entrée de test de référence ---------------------------------------------

def test_test_entry_prediction_matches_artifact(artifacts):
    """L'entrée de test (validation id 12452) doit reproduire l'artefact exactement."""
    result = predict_nightly_price(_item(), artifacts)
    assert result.price == config.TEST_ENTRY_EXPECTED_PREDICTION
    assert result.price == pytest.approx(264.4043431317544, rel=0, abs=0)
    assert result.total_dim == 274


def test_test_entry_description_is_used(artifacts):
    result = predict_nightly_price(_item(), artifacts)
    assert result.tfidf_nonzero > 0
    assert result.description_length > 0
    assert not result.description_empty


# --- reproduction des prédictions de validation ------------------------------

def test_validation_rows_reproduce_artifact(
    artifacts, dataset, validation_ids, validation_predictions
):
    """Reproduction stricte : prédictions identiques à l'artefact du Notebook 09."""
    ids = set(validation_ids)
    subset = dataset[dataset["id"].astype(str).isin(ids)].head(30)

    assert len(subset) == 30

    reference = validation_predictions.set_index("id")

    for _, row in subset.iterrows():
        item = config.ListingInput(
            accommodates=int(row["accommodates"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            bedrooms=float(row["bedrooms"]),
            beds=float(row["beds"]),
            bathroom_count=(
                None if np.isnan(row["bathroom_count"]) else float(row["bathroom_count"])
            ),
            minimum_nights=float(row["minimum_nights"]),
            maximum_nights=float(row["maximum_nights"]),
            neighbourhood_cleansed=str(row["neighbourhood_cleansed"]),
            property_type=str(row["property_type"]),
            room_type=str(row["room_type"]),
            description=str(row["description_clean"]),
        )
        predicted = predict_nightly_price(item, artifacts).price
        expected = float(reference.loc[str(row["id"]), "y_pred"])
        assert predicted == expected, (
            f"id={row['id']} : {predicted} != {expected}"
        )


# --- absence de réentraînement ----------------------------------------------

def test_predict_does_not_retrain(artifacts):
    before = artifacts.model.n_iter_
    components_before = artifacts.svd.components_.copy()
    vocab_before = len(artifacts.vectorizer.vocabulary_)

    predict_nightly_price(_item(), artifacts)
    predict_nightly_price(_item(description=""), artifacts)

    assert artifacts.model.n_iter_ == before == 83
    assert np.array_equal(artifacts.svd.components_, components_before)
    assert len(artifacts.vectorizer.vocabulary_) == vocab_before == 88959


# --- robustesse --------------------------------------------------------------

def test_empty_description_is_accepted(artifacts):
    result = predict_nightly_price(_item(description=""), artifacts)
    assert result.description_empty
    assert result.tfidf_nonzero == 0
    assert np.isfinite(result.price)
    assert result.price > 0


def test_none_description_is_accepted(artifacts):
    result = predict_nightly_price(_item(description=None), artifacts)
    assert result.description_empty
    assert np.isfinite(result.price)


def test_missing_bathroom_is_accepted(artifacts):
    result = predict_nightly_price(_item(bathroom_count=None), artifacts)
    assert np.isfinite(result.price)


def test_html_and_url_in_description_are_handled(artifacts):
    result = predict_nightly_price(
        _item(description="<p>Studio calme</p> Voir https://exemple.com/x</p>"),
        artifacts,
    )
    assert result.tfidf_nonzero > 0
    assert np.isfinite(result.price)


def test_prediction_is_deterministic(artifacts):
    first = predict_nightly_price(_item(), artifacts).price
    second = predict_nightly_price(_item(), artifacts).price
    assert first == second


def test_text_actually_changes_the_prediction(artifacts):
    """La description n'est pas ignorée : deux textes donnent deux prédictions."""
    with_text = predict_nightly_price(
        _item(description="Magnifique appartement bourgeois avec balcon et vue "
                           "dégagée sur la tour Eiffel, calme et lumineux."),
        artifacts,
    ).price
    without_text = predict_nightly_price(_item(description=""), artifacts).price
    assert with_text != without_text
