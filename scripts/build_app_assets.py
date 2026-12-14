"""Génère les ressources dérivées de l'application (lecture seule du dataset).

Usage :
    .venv-gpu\\Scripts\\python.exe scripts\\build_app_assets.py

Produit :
    app/assets/quartier_centroids.csv
        Centroïdes (latitude/longitude moyennes), effectif et prix moyen
        observé pour chacun des 20 quartiers, calculés sur l'intégralité des
        40 326 annonces du jeu de données.

Aucun fichier existant n'est modifié à part ce CSV d'asset (créé puis
réécrit uniquement dans app/assets/). Les datasets, notebooks et artefacts
sont ouverts en lecture seule.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

SOURCE = ROOT / "notebooks" / "data" / "processed" / "smartrent_eligible_with_description_nlp_v2.csv"
OUTPUT = config.PATH_CENTROIDS


def main() -> int:
    if not SOURCE.exists():
        print(f"ERREUR : dataset introuvable -> {SOURCE}")
        return 1

    df = pd.read_csv(
        SOURCE,
        usecols=[
            "latitude",
            "longitude",
            "neighbourhood_cleansed",
            "price_clean",
        ],
    )
    print(f"Dataset lu (lecture seule) : {len(df)} annonces")

    grouped = (
        df.groupby("neighbourhood_cleansed", as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            n_listings=("latitude", "size"),
            mean_price=("price_clean", "mean"),
        )
        .rename(columns={"neighbourhood_cleansed": "quartier"})
        .sort_values("quartier")
        .reset_index(drop=True)
    )

    grouped["latitude"] = grouped["latitude"].round(6)
    grouped["longitude"] = grouped["longitude"].round(6)
    grouped["mean_price"] = grouped["mean_price"].round(2)
    grouped["n_listings"] = grouped["n_listings"].astype(int)

    if len(grouped) != 20:
        print(f"ERREUR : 20 quartiers attendus, {len(grouped)} obtenus.")
        return 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(OUTPUT, index=False, encoding="utf-8")

    print(f"Écrit : {OUTPUT.relative_to(ROOT)} ({len(grouped)} quartiers)")
    print(grouped.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
