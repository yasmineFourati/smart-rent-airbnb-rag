
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"E:\SmartRent_ColdStart_V2")

DATASET = (
    ROOT
    / "notebooks"
    / "data"
    / "processed"
    / "smartrent_eligible_with_description_nlp_v2.csv"
)

SPLITS = (
    ROOT
    / "notebooks"
    / "data"
    / "processed"
    / "modeling_splits"
    / "split_assignments.parquet"
)

TFIDF_DIR = (
    ROOT
    / "artifacts"
    / "tfidf_campaign"
    / "run_20261210_152607_438156"
)

SVD_DIR = (
    ROOT
    / "artifacts"
    / "svd_campaign"
    / "run_20261210_153126"
)

EXPECTED_COUNTS = {
    "train": 28242,
    "validation": 6036,
    "test": 6048
}

EXPECTED_TOTAL = 40326

TABULAR_FEATURES = [
    "accommodates",
    "latitude",
    "longitude",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
    "bedrooms",
    "beds",
    "bathroom_count",
    "minimum_nights",
    "maximum_nights"
]

REQUIRED_COLUMNS = [
    "id",
    "host_id",
    "price_clean",
    "name_clean",
    "description_clean",
    "description_nlp"
] + TABULAR_FEATURES

PARTITIONS = ["train", "validation", "test"]


# ============================================================
# 2. OUTILS
# ============================================================

ERRORS = []
WARNINGS = []


def check(condition, message):

    if condition:
        print(f"[OK] {message}")
    else:
        print(f"[ERREUR] {message}")
        ERRORS.append(message)


def warning(message):

    print(f"[ATTENTION] {message}")
    WARNINGS.append(message)


def section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 3. VERIFICATION DES ENVIRONNEMENTS ET CHEMINS
# ============================================================

def audit_paths():

    section("1. ENVIRONNEMENT ET CHEMINS")

    print("Python :", sys.version.split()[0])
    print("NumPy :", np.__version__)
    print("Pandas :", pd.__version__)

    check(ROOT.exists(), "Racine du projet présente")
    check(DATASET.exists(), "Dataset V2 présent")
    check(SPLITS.exists(), "Fichier des partitions présent")
    check(TFIDF_DIR.exists(), "Dossier TF-IDF présent")
    check(SVD_DIR.exists(), "Dossier SVD présent")


# ============================================================
# 4. AUDIT DU DATASET
# ============================================================

def audit_dataset():

    section("2. AUDIT DU DATASET V2")

    df = pd.read_csv(DATASET)

    print("Dimensions :", df.shape)

    print("\nColonnes :")
    print(df.columns.tolist())

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    check(
        len(missing_columns) == 0,
        "Présence des variables nécessaires"
    )

    if missing_columns:
        print("Colonnes manquantes :", missing_columns)
        raise ValueError("Dataset incompatible avec le protocole.")

    check(
        len(df) == EXPECTED_TOTAL,
        "Nombre de lignes attendu"
    )

    check(
        df["id"].notna().all(),
        "Identifiants sans valeurs manquantes"
    )

    check(
        df["id"].is_unique,
        "Identifiants uniques"
    )

    check(
        df["host_id"].notna().all(),
        "host_id sans valeurs manquantes"
    )

    check(
        df["price_clean"].notna().all(),
        "Cible sans valeurs manquantes"
    )

    check(
        (df["price_clean"] > 0).all(),
        "Prix strictement positifs"
    )

    print("\nValeurs manquantes des variables :")

    print(
        df[TABULAR_FEATURES]
        .isna()
        .sum()
        .to_string()
    )

    print("\nTextes vides :")

    for col in ["name_clean", "description_nlp"]:

        empty = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

        print(f"{col} : {empty}")

    print("\nStatistiques de la cible :")
    print(df["price_clean"].describe())

    return df


# ============================================================
# 5. AUDIT DES PARTITIONS ET DES HOTES
# ============================================================

def audit_splits(df):

    section("3. AUDIT DES PARTITIONS")

    splits = pd.read_parquet(SPLITS)

    print("Dimensions du fichier :", splits.shape)
    print("Colonnes :", splits.columns.tolist())

    required_split_columns = ["id", "partition"]

    check(
        all(c in splits.columns for c in required_split_columns),
        "Colonnes id et partition présentes"
    )

    if not all(c in splits.columns for c in required_split_columns):
        raise ValueError("Structure du fichier de partitions incorrecte.")

    check(
        splits["id"].is_unique,
        "Un seul enregistrement de partition par annonce"
    )

    print("\nEffectifs des partitions :")

    counts = splits["partition"].value_counts()

    print(counts.to_string())

    for partition, expected in EXPECTED_COUNTS.items():

        actual = int(counts.get(partition, 0))

        check(
            actual == expected,
            f"{partition} : {actual} lignes, {expected} attendues"
        )

    df_ids = set(df["id"].astype(str))
    split_ids = set(splits["id"].astype(str))

    check(
        df_ids == split_ids,
        "Correspondance exacte des IDs dataset / partitions"
    )

    merged = df[["id", "host_id"]].copy()

    merged["id"] = merged["id"].astype(str)

    split_copy = splits.copy()
    split_copy["id"] = split_copy["id"].astype(str)

    merged = merged.merge(
        split_copy[["id", "partition"]],
        on="id",
        how="left",
        validate="one_to_one"
    )

    check(
        merged["partition"].notna().all(),
        "Toutes les annonces possèdent une partition"
    )

    host_partitions = (
        merged.groupby("host_id")["partition"]
        .nunique()
    )

    overlapping_hosts = int(
        (host_partitions > 1).sum()
    )

    print("\nHôtes présents dans plusieurs partitions :")
    print(overlapping_hosts)

    check(
        overlapping_hosts == 0,
        "Séparation stricte des host_id"
    )

    print("\nNombre d'hôtes par partition :")

    print(
        merged.groupby("partition")["host_id"]
        .nunique()
        .to_string()
    )

    warning(
        "La séparation des logements physiques n'est pas démontrée "
        "par le seul contrôle de host_id."
    )

    return merged


# ============================================================
# 6. AUDIT DES MATRICES SVD
# ============================================================

def audit_svd():

    section("4. AUDIT DES ARTEFACTS SVD")

    metadata_path = SVD_DIR / "metadata.json"

    check(
        metadata_path.exists(),
        "Métadonnées SVD présentes"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    print("\nStratégie :")
    print(metadata.get("strategy"))

    print("\nPartitions déclarées :")
    print(metadata.get("partitions"))

    for branch in ["title", "description"]:

        print(f"\n--- {branch.upper()} ---")

        model_path = (
            SVD_DIR
            / f"svd_{branch}_200.joblib"
        )

        check(
            model_path.exists(),
            f"Modèle SVD {branch} présent"
        )

        for partition in PARTITIONS:

            path = (
                SVD_DIR
                / f"{branch}_{partition}_svd200.npy"
            )

            check(
                path.exists(),
                f"Matrice {branch}/{partition} présente"
            )

            if not path.exists():
                continue

            matrix = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False
            )

            expected_shape = (
                EXPECTED_COUNTS[partition],
                200
            )

            check(
                matrix.shape == expected_shape,
                f"{branch}/{partition} : dimensions {matrix.shape}"
            )

            check(
                np.isfinite(matrix).all(),
                f"{branch}/{partition} : valeurs finies"
            )

            print(
                f"{partition} : "
                f"{matrix.shape}, "
                f"{matrix.dtype}"
            )

    # Correspondance des IDs copiée dans le dossier SVD.

    row_ids_path = SVD_DIR / "matrix_row_ids.csv"

    check(
        row_ids_path.exists(),
        "Fichier matrix_row_ids.csv présent"
    )

    if row_ids_path.exists():

        row_ids = pd.read_csv(row_ids_path)

        print("\nStructure de matrix_row_ids.csv :")
        print("Dimensions :", row_ids.shape)
        print("Colonnes :", row_ids.columns.tolist())
        print(row_ids.head(3).to_string())

        warning(
            "La correspondance ligne par ligne entre les matrices "
            "SVD et les IDs doit être confirmée selon la structure "
            "exacte de ce fichier."
        )


# ============================================================
# 7. AUDIT DES ARTEFACTS TF-IDF
# ============================================================

def audit_tfidf():

    section("5. AUDIT DES ARTEFACTS TF-IDF")

    metadata_path = TFIDF_DIR / "metadata.json"

    check(
        metadata_path.exists(),
        "Métadonnées TF-IDF présentes"
    )

    expected_shapes = {
        "title": 14243,
        "description": 88959
    }

    for branch, features in expected_shapes.items():

        for partition in PARTITIONS:

            path = (
                TFIDF_DIR
                / f"tfidf_{branch}_{partition}.npz"
            )

            check(
                path.exists(),
                f"TF-IDF {branch}/{partition} présent"
            )

            if path.exists():

                from scipy import sparse

                matrix = sparse.load_npz(path)

                expected_shape = (
                    EXPECTED_COUNTS[partition],
                    features
                )

                check(
                    matrix.shape == expected_shape,
                    f"Dimensions TF-IDF {branch}/{partition}"
                )

                print(
                    f"{branch}/{partition} : "
                    f"{matrix.shape}, "
                    f"nnz={matrix.nnz:,}"
                )


# ============================================================
# 8. INVENTAIRE DES ANCIENS ARTEFACTS
# ============================================================

def inventory_previous_work():

    section("6. INVENTAIRE DES ANCIENS ARTEFACTS")

    search_directories = [
        ROOT / "notebooks",
        ROOT / "artifacts",
        ROOT / "models"
    ]

    extensions = {
        ".joblib",
        ".pkl",
        ".pickle",
        ".ipynb"
    }

    found = []

    for directory in search_directories:

        if not directory.exists():
            continue

        for path in directory.rglob("*"):

            if not path.is_file():
                continue

            if any(
                part in {".venv", ".venv-gpu", "__pycache__"}
                for part in path.parts
            ):
                continue

            if path.suffix.lower() in extensions:

                found.append(path)

    print(f"\nFichiers identifiés : {len(found)}")

    for path in sorted(found):

        size_mb = path.stat().st_size / (1024 ** 2)

        print(
            f"{path.relative_to(ROOT)} "
            f"({size_mb:.2f} MiB)"
        )

    print(
        "\nCet inventaire ne charge et ne modifie aucun ancien modèle."
    )


# ============================================================
# 9. RAPPORT FINAL
# ============================================================

def main():

    print("=" * 65)
    print("SMARTRENT — AUDIT PREALABLE AUX EXPERIENCES")
    print("MODE LECTURE SEULE — AUCUN ENTRAINEMENT")
    print("=" * 65)

    audit_paths()

    df = audit_dataset()

    audit_splits(df)

    audit_svd()

    audit_tfidf()

    inventory_previous_work()

    section("7. BILAN FINAL")

    print("Nombre d'erreurs :", len(ERRORS))
    print("Nombre d'avertissements :", len(WARNINGS))

    if ERRORS:

        print("\nAUDIT NON VALIDE")

        for item in ERRORS:
            print("-", item)

    else:

        print("\nCONTROLES TECHNIQUES PASSÉS")

    if WARNINGS:

        print("\nPoints nécessitant une vérification :")

        for item in WARNINGS:
            print("-", item)

    print("\nAucun modèle entraîné.")
    print("Aucun dataset modifié.")
    print("Aucun artefact modifié.")
    print("Aucun fichier de résultat créé.")


if __name__ == "__main__":
    main()
