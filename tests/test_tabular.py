"""Construction de la ligne tabulaire : ordre des colonnes, dtypes, valeurs."""

from __future__ import annotations

import math

import pandas as pd

from src import config
from src.tabular import build_tabular_frame


def _item(**overrides):
    values = dict(config.TEST_ENTRY)
    values.pop("description", None)
    values.update(overrides)
    return config.ListingInput(**values)


def test_column_order_is_exact():
    frame = build_tabular_frame(_item())
    assert list(frame.columns) == config.TABULAR_FEATURES
    assert list(frame.columns[:8]) == config.NUMERIC_FEATURES
    assert list(frame.columns[8:]) == config.CATEGORICAL_FEATURES


def test_single_row_shape():
    frame = build_tabular_frame(_item())
    assert frame.shape == (1, 11)


def test_dtypes_match_training():
    frame = build_tabular_frame(_item())
    assert frame["accommodates"].dtype == "int64"
    for name in config.NUMERIC_FEATURES[1:]:
        assert frame[name].dtype == "float64"
    for name in config.CATEGORICAL_FEATURES:
        assert str(frame[name].dtype) == "string"


def test_bathroom_missing_becomes_nan():
    frame = build_tabular_frame(_item(bathroom_count=None))
    assert math.isnan(frame.loc[0, "bathroom_count"])


def test_values_are_preserved():
    item = _item(
        accommodates=6,
        latitude=48.85,
        longitude=2.35,
        bedrooms=3.0,
        beds=4.0,
        bathroom_count=2.5,
        minimum_nights=2.0,
        maximum_nights=60.0,
    )
    frame = build_tabular_frame(item)
    assert frame.loc[0, "accommodates"] == 6
    assert frame.loc[0, "bathroom_count"] == 2.5
    assert frame.loc[0, "maximum_nights"] == 60.0
    assert frame.loc[0, "neighbourhood_cleansed"] == "Popincourt"


def test_tabular_transform_has_74_features(artifacts):
    frame = build_tabular_frame(_item())
    matrix = artifacts.preprocessor.transform(frame)
    assert matrix.shape == (1, 74)


def test_unknown_category_is_ignored(artifacts):
    """handle_unknown='ignore' : une catégorie inconnue ne casse rien."""
    frame = build_tabular_frame(
        _item(
            neighbourhood_cleansed="QuartierInexistant",
            property_type="TypeInconnu",
            room_type="TypeInconnu",
        )
    )
    matrix = artifacts.preprocessor.transform(frame)
    assert matrix.shape == (1, 74)
    assert not pd.isna(matrix).any()


def test_numeric_out_of_range_still_transforms(artifacts):
    """Le préprocesseur n'impose aucune borne : la validation est à l'interface."""
    frame = build_tabular_frame(_item(latitude=0.0, longitude=0.0))
    matrix = artifacts.preprocessor.transform(frame)
    assert matrix.shape == (1, 74)
