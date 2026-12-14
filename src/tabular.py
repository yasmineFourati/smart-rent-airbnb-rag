"""Construction de la ligne tabulaire unique, dans l'ordre exact du Notebook 09."""

from __future__ import annotations

import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    NUMERIC_DTYPES,
    NUMERIC_FEATURES,
    TABULAR_FEATURES,
    ListingInput,
)


def build_tabular_frame(item: ListingInput) -> pd.DataFrame:
    """Construit un DataFrame d'une ligne aux 11 colonnes attendues.

    - colonnes strictement dans l'ordre ``TABULAR_FEATURES`` ;
    - dtypes numériques identiques à ceux de l'entraînement (``int64`` pour
      ``accommodates``, ``float64`` pour le reste) ;
    - ``bathroom_count`` absent/``None`` → ``NaN``, imputé par la médiane par le
      préprocesseur (comme à l'entraînement).
    """
    values = item.tabular_values()

    row: dict[str, object] = {}
    for name in NUMERIC_FEATURES:
        value = values[name]
        row[name] = float("nan") if value is None else value
    for name in CATEGORICAL_FEATURES:
        row[name] = values[name]

    frame = pd.DataFrame([row], columns=TABULAR_FEATURES)

    for name, dtype in NUMERIC_DTYPES.items():
        frame[name] = frame[name].astype(dtype)

    # Variables catégorielles en « string » pandas, comme à l'entraînement.
    for name in CATEGORICAL_FEATURES:
        frame[name] = frame[name].astype("string")

    assert list(frame.columns) == TABULAR_FEATURES, list(frame.columns)
    return frame
