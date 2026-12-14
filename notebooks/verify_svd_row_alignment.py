
from pathlib import Path
import pandas as pd

ROOT = Path(r"E:\SmartRent_ColdStart_V2")

DATASET = (
    ROOT / "notebooks" / "data" / "processed"
    / "smartrent_eligible_with_description_nlp_v2.csv"
)

SPLITS = (
    ROOT / "notebooks" / "data" / "processed"
    / "modeling_splits" / "split_assignments.parquet"
)

ROW_IDS = (
    ROOT / "artifacts" / "tfidf_campaign"
    / "run_20261210_152607_438156"
    / "matrix_row_ids.csv"
)

df = pd.read_csv(DATASET, usecols=["id"])
splits = pd.read_parquet(SPLITS)
row_ids = pd.read_csv(ROW_IDS)

print("=" * 60)
print("VERIFICATION DE L'ALIGNEMENT DES MATRICES SVD")
print("=" * 60)

print("\nColonnes matrix_row_ids.csv :")
print(row_ids.columns.tolist())

print("\nAperçu :")
print(row_ids.head(10).to_string(index=False))

print("\nDimensions :", row_ids.shape)

# Recherche des colonnes utiles
id_candidates = [
    c for c in row_ids.columns
    if c.lower() in ["id", "listing_id", "row_id"]
]

partition_candidates = [
    c for c in row_ids.columns
    if c.lower() in ["partition", "split", "dataset"]
]

if len(id_candidates) != 1:
    raise ValueError(
        "Impossible d'identifier sans ambiguïté "
        "la colonne des IDs."
    )

id_col = id_candidates[0]

if len(partition_candidates) != 1:
    raise ValueError(
        "Impossible d'identifier sans ambiguïté "
        "la colonne partition."
    )

partition_col = partition_candidates[0]

# Normalisation des IDs
row_ids[id_col] = row_ids[id_col].astype(str)
splits["id"] = splits["id"].astype(str)
df["id"] = df["id"].astype(str)

print("\nDoublons dans le fichier row IDs :",
      row_ids[id_col].duplicated().sum())

print("\nEffectifs par partition :")
print(row_ids[partition_col].value_counts().to_string())

# Vérification des IDs
for partition in ["train", "validation", "test"]:

    actual = row_ids.loc[
        row_ids[partition_col] == partition,
        id_col
    ].tolist()

    expected = splits.loc[
        splits["partition"] == partition,
        "id"
    ].tolist()

    print(f"\n{partition.upper()}")

    print("Nombre de lignes :", len(actual))

    print("IDs identiques dans le même ordre :",
          actual == expected)

    print("Ensemble des IDs identique :",
          set(actual) == set(expected))

print("\nVérification terminée.")
