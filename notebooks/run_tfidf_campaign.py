
# -*- coding: utf-8 -*-
"""
SmartRent Cold-Start — Campagne TF-IDF (titre + description)

Protocole :
- Comparaison min_df = 1, 2, 3 sur Train uniquement.
- Choix explicite de min_df par l'utilisateur.
- Ajustement de deux vectoriseurs indépendants sur Train :
    * name_clean
    * description_nlp
- Transformation Train / Validation / Test.
- Sauvegarde des matrices CSR, vectoriseurs, IDs et métadonnées.
- Vérification des artefacts après rechargement.

Aucun SVD.
Aucun modèle prédictif.
Aucune modification des datasets sources ou des partitions.

Exécution depuis la racine du projet :
    python notebooks/run_tfidf_campaign.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT
    / "notebooks"
    / "data"
    / "processed"
    / "smartrent_eligible_with_description_nlp_v2.csv"
)

SPLITS_PATH = (
    ROOT
    / "notebooks"
    / "data"
    / "processed"
    / "modeling_splits"
    / "split_assignments.parquet"
)

OUTPUT_BASE = ROOT / "artifacts" / "tfidf_campaign"

MIN_DF_CANDIDATES = (1, 2, 3)

EXPECTED_COUNTS = {
    "train": 28242,
    "validation": 6036,
    "test": 6048,
}

PARTITION_ORDER = ("train", "validation", "test")

TEXT_COLUMNS = {
    "title": "name_clean",
    "description": "description_nlp",
}


# ============================================================
# 2. FONCTIONS GÉNÉRALES
# ============================================================

def stop(message: str, code: int = 1) -> None:
    print(f"\n[ARRÊT] {message}")
    raise SystemExit(code)


def canonicalize_id(value, label: str) -> str:
    """
    Normalise un ID sans conversion intermédiaire en float64.

    Les chaînes numériques et les entiers sont acceptés.
    Les flottants ne sont acceptés que si leur valeur reste
    dans la zone de précision entière exacte de float64.
    """

    if pd.isna(value):
        raise ValueError(f"{label}: identifiant manquant.")

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label}: identifiant booléen invalide.")

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        number = float(value)

        if not np.isfinite(number) or not number.is_integer():
            raise ValueError(f"{label}: identifiant flottant invalide.")

        if abs(number) > 2**53:
            raise ValueError(
                f"{label}: ID flottant supérieur à 2**53. "
                "Précision potentiellement perdue."
            )

        return str(int(number))

    text = str(value).strip()

    if not text:
        raise ValueError(f"{label}: identifiant vide.")

    # Les IDs Airbnb attendus sont des identifiants entiers.
    if not re.fullmatch(r"[+]?\d+", text):
        raise ValueError(
            f"{label}: identifiant non entier ou format inattendu : {text!r}"
        )

    return str(int(text))


def normalize_ids(series: pd.Series, label: str) -> pd.Series:
    try:
        values = [
            canonicalize_id(value, label)
            for value in series.tolist()
        ]
    except ValueError as exc:
        stop(str(exc))

    return pd.Series(values, index=series.index, dtype="string")


def detect_split_column(
    splits: pd.DataFrame,
) -> tuple[str, dict[str, str]]:

    aliases = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test",
    }

    candidates = []

    for col in splits.columns:
        values = set(
            splits[col]
            .dropna()
            .astype(str)
            .str.strip()
            .str.lower()
            .unique()
        )

        mapped = {
            aliases[value]
            for value in values
            if value in aliases
        }

        if mapped == {"train", "validation", "test"}:
            if all(value in aliases for value in values):
                candidates.append(
                    (col, {value: aliases[value] for value in values})
                )

    if len(candidates) != 1:
        stop(
            "Impossible d'identifier sans ambiguïté la colonne "
            "de partition. "
            f"Colonnes disponibles : {list(splits.columns)}. "
            f"Candidats : {[item[0] for item in candidates]}."
        )

    return candidates[0]


def make_vectorizer(min_df: int) -> TfidfVectorizer:

    return TfidfVectorizer(
        min_df=min_df,
        max_df=0.98,
        ngram_range=(1, 2),
        lowercase=True,
        strip_accents=None,
        stop_words=None,
        sublinear_tf=True,
        norm="l2",
        use_idf=True,
        dtype=np.float32,
    )


def matrix_stats(
    matrix: sparse.csr_matrix,
    elapsed_seconds: float,
) -> dict:

    matrix = matrix.tocsr()

    total = matrix.shape[0] * matrix.shape[1]

    return {
        "documents": int(matrix.shape[0]),
        "vocabulary": int(matrix.shape[1]),
        "nnz": int(matrix.nnz),
        "density_percent": (
            float(100.0 * matrix.nnz / total)
            if total else 0.0
        ),
        "sparsity_percent": (
            float(100.0 * (1.0 - matrix.nnz / total))
            if total else 0.0
        ),
        "zero_vectors": int(
            np.count_nonzero(
                np.asarray(matrix.getnnz(axis=1)) == 0
            )
        ),
        "csr_mib": float(
            (
                matrix.data.nbytes
                + matrix.indices.nbytes
                + matrix.indptr.nbytes
            ) / (1024**2)
        ),
        "fit_transform_seconds": float(elapsed_seconds),
    }


def sha256_ids(values: list[str]) -> str:
    payload = "\n".join(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def create_output_directory() -> Path:
    """
    Crée un nouveau dossier horodaté.
    Aucun dossier de campagne existant n'est écrasé.
    """

    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_BASE / f"run_{timestamp}"

    if output_dir.exists():
        stop(
            "Le dossier de sortie existe déjà. "
            f"Aucun écrasement : {output_dir}"
        )

    output_dir.mkdir(parents=False, exist_ok=False)

    return output_dir


# ============================================================
# 3. CHARGEMENT ET CONTRÔLE DES DONNÉES
# ============================================================

def load_and_validate_sources():

    print("\n[1/7] Chargement et contrôle des sources")

    if not DATASET_PATH.is_file():
        stop(f"Dataset V2 introuvable : {DATASET_PATH}")

    if not SPLITS_PATH.is_file():
        stop(f"Partitions introuvables : {SPLITS_PATH}")

    # Lecture de l'ID en chaîne pour préserver sa valeur exacte.
    data = pd.read_csv(
        DATASET_PATH,
        low_memory=False,
        dtype={"id": "string"},
    )

    splits = pd.read_parquet(SPLITS_PATH)

    required_data = {"id", *TEXT_COLUMNS.values()}
    missing_data = required_data - set(data.columns)

    if missing_data:
        stop(
            "Colonnes absentes du dataset V2 : "
            f"{sorted(missing_data)}"
        )

    if "id" not in splits.columns:
        stop(
            "Colonne id absente du fichier de partitions. "
            f"Colonnes disponibles : {list(splits.columns)}"
        )

    data = data.copy()
    splits = splits.copy()

    data["_id_key"] = normalize_ids(data["id"], "Dataset V2")
    splits["_id_key"] = normalize_ids(splits["id"], "Partitions")

    if data["_id_key"].duplicated().any():
        stop("Le dataset V2 contient des IDs dupliqués.")

    if splits["_id_key"].duplicated().any():
        stop("Le fichier de partitions contient des IDs dupliqués.")

    split_col, split_aliases = detect_split_column(splits)

    splits["_partition"] = (
        splits[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(split_aliases)
    )

    if splits["_partition"].isna().any():
        stop("Certaines valeurs de partition ne sont pas reconnues.")

    data_ids = set(data["_id_key"].tolist())
    split_ids = set(splits["_id_key"].tolist())

    if data_ids != split_ids:
        stop(
            "Les ensembles d'IDs ne correspondent pas : "
            f"{len(data_ids - split_ids)} IDs absents des partitions ; "
            f"{len(split_ids - data_ids)} IDs absents du dataset."
        )

    merged = data.merge(
        splits[["_id_key", "_partition"]],
        on="_id_key",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    counts = merged["_partition"].value_counts().to_dict()

    print(f"Colonne de partition détectée : {split_col}")
    print(f"Effectifs : {counts}")

    if counts != EXPECTED_COUNTS:
        stop(
            "Effectifs différents des effectifs attendus : "
            f"{EXPECTED_COUNTS}"
        )

    for column in TEXT_COLUMNS.values():
        merged[column] = merged[column].fillna("").astype(str)

    partitions = {
        name: merged.loc[
            merged["_partition"] == name
        ].copy()
        for name in PARTITION_ORDER
    }

    for name, frame in partitions.items():
        if len(frame) != EXPECTED_COUNTS[name]:
            stop(
                f"Effectif incorrect pour {name} : {len(frame)}"
            )

    print(f"Dataset : {len(merged):,} lignes")
    print("Correspondance exacte des IDs : OK")
    print("Unicité des IDs : OK")

    return partitions, split_col


# ============================================================
# 4. COMPARAISON STRUCTURELLE MIN_DF
# ============================================================

def compare_min_df(partitions):

    print("\n[2/7] Comparaison min_df=1, 2, 3 — Train uniquement")

    train = partitions["train"]

    comparison = {}

    for branch, column in TEXT_COLUMNS.items():

        texts = train[column].tolist()
        comparison[branch] = {}

        print(f"\nBranche : {branch}")

        for min_df in MIN_DF_CANDIDATES:

            vectorizer = make_vectorizer(min_df)

            start = time.perf_counter()

            try:
                matrix = vectorizer.fit_transform(texts).tocsr()
            except ValueError as exc:
                stop(
                    f"Échec TF-IDF ({branch}, min_df={min_df}) : {exc}"
                )

            elapsed = time.perf_counter() - start

            stats = matrix_stats(matrix, elapsed)

            comparison[branch][str(min_df)] = stats

            print(
                f"min_df={min_df} | "
                f"vocab={stats['vocabulary']:,} | "
                f"NNZ={stats['nnz']:,} | "
                f"densité={stats['density_percent']:.6f}% | "
                f"vecteurs nuls={stats['zero_vectors']:,} | "
                f"CSR={stats['csr_mib']:.2f} MiB | "
                f"temps={elapsed:.2f}s"
            )

            del matrix
            del vectorizer

        del texts

    print(
        "\nComparaison terminée. "
        "Les vectoriseurs candidats ont été libérés."
    )
    print(
        "Aucune donnée Validation/Test n'a servi "
        "à ajuster les vectoriseurs."
    )

    return comparison


# ============================================================
# 5. CHOIX MIN_DF
# ============================================================

def choose_min_df() -> int:

    print("\n[3/7] Choix explicite de min_df")
    print(
        "Les statistiques structurelles ne mesurent pas "
        "la qualité prédictive."
    )
    print("Le choix reste à confirmer par l'utilisateur.")

    while True:

        answer = input(
            "Choisir min_df (1, 2 ou 3), ou q pour arrêter : "
        ).strip().lower()

        if answer == "q":
            stop(
                "Arrêt demandé après comparaison. "
                "Aucun artefact final de campagne sauvegardé.",
                0,
            )

        if answer in {"1", "2", "3"}:
            return int(answer)

        print("Entrée invalide. Saisir 1, 2, 3 ou q.")


# ============================================================
# 6. AJUSTEMENT FINAL ET SAUVEGARDE
# ============================================================

def initialize_metadata(
    selected_min_df,
    comparison,
    split_col,
):

    return {
        "project": "SmartRent Cold-Start",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_min_df": selected_min_df,
        "selection_note": (
            "Choix explicite de l'utilisateur après comparaison "
            "structurelle. Aucune performance prédictive n'a "
            "été mesurée à cette étape."
        ),
        "dataset_path": str(DATASET_PATH),
        "splits_path": str(SPLITS_PATH),
        "split_column": split_col,
        "expected_counts": EXPECTED_COUNTS,
        "text_columns": TEXT_COLUMNS,
        "tfidf_parameters": {
            "min_df": selected_min_df,
            "max_df": 0.98,
            "ngram_range": [1, 2],
            "lowercase": True,
            "strip_accents": None,
            "stop_words": None,
            "sublinear_tf": True,
            "norm": "l2",
            "use_idf": True,
            "dtype": "float32",
        },
        "comparison_train_only": comparison,
        "partitions": {},
        "branches": {},
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "svd_executed": False,
        "predictive_model_trained": False,
    }


def save_id_order(partitions, output_dir, metadata):

    id_rows = []

    for partition_name in PARTITION_ORDER:

        frame = partitions[partition_name]
        ids = frame["_id_key"].tolist()

        metadata["partitions"][partition_name] = {
            "rows": len(ids),
            "ids_sha256": sha256_ids(ids),
        }

        id_rows.extend(
            {
                "partition": partition_name,
                "matrix_row": row_index,
                "id": identifier,
            }
            for row_index, identifier in enumerate(ids)
        )

    ids_path = output_dir / "matrix_row_ids.csv"

    pd.DataFrame(id_rows).to_csv(
        ids_path,
        index=False,
    )

    return ids_path


def fit_transform_and_save(
    partitions,
    output_dir,
    metadata,
    selected_min_df,
):

    print(
        f"\n[4/7] Ajustement final et transformations "
        f"— min_df={selected_min_df}"
    )

    for branch, column in TEXT_COLUMNS.items():

        print(f"\nBranche {branch} ({column})")

        train_texts = partitions["train"][column].tolist()

        vectorizer = make_vectorizer(selected_min_df)

        start = time.perf_counter()

        train_matrix = vectorizer.fit_transform(
            train_texts
        ).tocsr()

        fit_seconds = time.perf_counter() - start

        del train_texts

        vectorizer_path = (
            output_dir / f"tfidf_{branch}_vectorizer.joblib"
        )

        joblib.dump(
            vectorizer,
            vectorizer_path,
            compress=3,
        )

        branch_meta = {
            "vectorizer_file": vectorizer_path.name,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "fit_seconds": float(fit_seconds),
            "matrices": {},
        }

        for partition_name in PARTITION_ORDER:

            if partition_name == "train":

                matrix = train_matrix
                transform_seconds = None

            else:

                texts = partitions[partition_name][column].tolist()

                start = time.perf_counter()

                matrix = vectorizer.transform(texts).tocsr()

                transform_seconds = (
                    time.perf_counter() - start
                )

                del texts

            matrix_path = (
                output_dir
                / f"tfidf_{branch}_{partition_name}.npz"
            )

            sparse.save_npz(
                matrix_path,
                matrix,
                compressed=True,
            )

            branch_meta["matrices"][partition_name] = {
                "file": matrix_path.name,
                "shape": [
                    int(matrix.shape[0]),
                    int(matrix.shape[1]),
                ],
                "nnz": int(matrix.nnz),
                "csr_mib": float(
                    (
                        matrix.data.nbytes
                        + matrix.indices.nbytes
                        + matrix.indptr.nbytes
                    ) / (1024**2)
                ),
                "transform_seconds": transform_seconds,
            }

            print(
                f"  {partition_name}: "
                f"shape={matrix.shape}, "
                f"NNZ={matrix.nnz:,}, "
                f"fichier={matrix_path.name}"
            )

            if partition_name != "train":
                del matrix

        # Le dictionnaire est initialisé dès la création des métadonnées.
        metadata["branches"][branch] = branch_meta

        del train_matrix
        del vectorizer


# ============================================================
# 7. VÉRIFICATION APRÈS RECHARGEMENT
# ============================================================

def verify_id_order(
    partitions,
    ids_df,
    metadata,
):

    required_columns = {
        "partition",
        "matrix_row",
        "id",
    }

    if not required_columns.issubset(ids_df.columns):
        stop(
            "Colonnes incorrectes dans matrix_row_ids.csv."
        )

    for partition_name in PARTITION_ORDER:

        saved_ids = (
            ids_df.loc[
                ids_df["partition"] == partition_name
            ]
            .sort_values("matrix_row")
        )

        saved_ids_list = saved_ids["id"].astype(str).tolist()

        expected_ids = (
            partitions[partition_name]["_id_key"]
            .astype(str)
            .tolist()
        )

        if saved_ids_list != expected_ids:
            stop(
                "Ordre des IDs incorrect pour la partition "
                f"{partition_name}."
            )

        expected_hash = metadata["partitions"][partition_name][
            "ids_sha256"
        ]

        if sha256_ids(saved_ids_list) != expected_hash:
            stop(
                f"Hash des IDs incorrect pour {partition_name}."
            )

        if len(saved_ids_list) != EXPECTED_COUNTS[partition_name]:
            stop(
                f"Nombre d'IDs incorrect pour {partition_name}."
            )

    print("Ordre exact des IDs : vérifié pour les trois partitions.")


def verify_saved_artifacts(
    partitions,
    output_dir,
    metadata,
):

    print("\n[5/7] Sauvegarde des métadonnées")

    metadata_path = output_dir / "metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n[6/7] Vérification par rechargement")

    ids_df = pd.read_csv(
        output_dir / "matrix_row_ids.csv",
        dtype={
            "id": "string",
            "partition": "string",
        },
    )

    verify_id_order(
        partitions,
        ids_df,
        metadata,
    )

    for branch, column in TEXT_COLUMNS.items():

        vectorizer_path = (
            output_dir / f"tfidf_{branch}_vectorizer.joblib"
        )

        if not vectorizer_path.is_file():
            stop(f"Vectoriseur manquant : {vectorizer_path}")

        vectorizer = joblib.load(vectorizer_path)

        expected_vocab = metadata["branches"][branch][
            "vocabulary_size"
        ]

        if len(vectorizer.vocabulary_) != expected_vocab:
            stop(
                f"Vocabulaire incohérent après rechargement : {branch}."
            )

        for partition_name in PARTITION_ORDER:

            matrix_info = metadata["branches"][branch][
                "matrices"
            ][partition_name]

            matrix_path = output_dir / matrix_info["file"]

            if not matrix_path.is_file():
                stop(f"Matrice manquante : {matrix_path}")

            loaded = sparse.load_npz(matrix_path)

            if not sparse.isspmatrix_csr(loaded):
                stop(
                    f"Matrice sauvegardée non CSR : "
                    f"{branch}/{partition_name}."
                )

            expected_shape = tuple(matrix_info["shape"])

            if loaded.shape != expected_shape:
                stop(
                    f"Dimensions incorrectes : "
                    f"{branch}/{partition_name}."
                )

            if loaded.shape[0] != EXPECTED_COUNTS[partition_name]:
                stop(
                    f"Nombre de lignes incorrect : "
                    f"{branch}/{partition_name}."
                )

            if loaded.shape[1] != len(vectorizer.vocabulary_):
                stop(
                    f"Dimension du vocabulaire incorrecte : "
                    f"{branch}/{partition_name}."
                )

            if loaded.dtype != np.float32:
                stop(
                    f"Type incorrect : {branch}/{partition_name} "
                    f"({loaded.dtype})."
                )

            if loaded.nnz != matrix_info["nnz"]:
                stop(
                    f"NNZ incohérent : {branch}/{partition_name}."
                )

            del loaded

        # Vérification déterministe d'un échantillon de chaque partition.
        for partition_name in PARTITION_ORDER:

            frame = partitions[partition_name]

            sample_size = min(32, len(frame))

            sample_texts = (
                frame[column]
                .iloc[:sample_size]
                .tolist()
            )

            rebuilt = vectorizer.transform(
                sample_texts
            ).tocsr()

            saved = sparse.load_npz(
                output_dir
                / metadata["branches"][branch]["matrices"][
                    partition_name
                ]["file"]
            ).tocsr()

            saved_sample = saved[:sample_size]

            if rebuilt.shape != saved_sample.shape:
                stop(
                    f"Dimensions d'échantillon incorrectes : "
                    f"{branch}/{partition_name}."
                )

            difference = (rebuilt != saved_sample).nnz

            if difference != 0:
                stop(
                    f"Vérification déterministe échouée : "
                    f"{branch}/{partition_name}."
                )

            del sample_texts
            del rebuilt
            del saved
            del saved_sample

        print(
            f"{branch} : vectoriseur, trois matrices et "
            "échantillons vérifiés."
        )

        del vectorizer

    # Relecture finale des métadonnées.
    with metadata_path.open("r", encoding="utf-8") as file:
        reloaded_metadata = json.load(file)

    if set(reloaded_metadata["branches"]) != set(TEXT_COLUMNS):
        stop("Métadonnées des branches incomplètes.")

    print("Métadonnées JSON : rechargement réussi.")


# ============================================================
# 8. FONCTION PRINCIPALE
# ============================================================

def main():

    print("=" * 72)
    print("SMARTRENT — CAMPAGNE TF-IDF")
    print("=" * 72)

    print(f"Racine projet : {ROOT}")
    print(f"Python : {sys.version.split()[0]}")

    print(
        f"NumPy={np.__version__} | "
        f"Pandas={pd.__version__} | "
        f"SciPy={scipy.__version__}"
    )

    print(
        f"scikit-learn={sklearn.__version__} | "
        f"joblib={joblib.__version__}"
    )

    partitions, split_col = load_and_validate_sources()

    comparison = compare_min_df(partitions)

    selected_min_df = choose_min_df()

    output_dir = create_output_directory()

    metadata = initialize_metadata(
        selected_min_df=selected_min_df,
        comparison=comparison,
        split_col=split_col,
    )

    save_id_order(
        partitions=partitions,
        output_dir=output_dir,
        metadata=metadata,
    )

    fit_transform_and_save(
        partitions=partitions,
        output_dir=output_dir,
        metadata=metadata,
        selected_min_df=selected_min_df,
    )

    verify_saved_artifacts(
        partitions=partitions,
        output_dir=output_dir,
        metadata=metadata,
    )

    print("\n[7/7] Bilan")

    print(f"Dossier sauvegardé : {output_dir}")
    print(f"Configuration retenue : min_df={selected_min_df}")

    print("Vectoriseurs ajustés sur Train uniquement : OUI")
    print("Validation/Test utilisés pour fit : NON")
    print("Ordre exact des IDs vérifié : OUI")
    print("Matrices CSR rechargées et vérifiées : OUI")
    print("Échantillons transformés et comparés : OUI")
    print("SVD exécuté : NON")
    print("Modèle prédictif entraîné : NON")
    print("Datasets sources modifiés : NON")
    print("Partitions modifiées : NON")
    print("Anciens artefacts écrasés : NON")

    print("\nCampagne TF-IDF terminée avec vérifications réussies.")


if __name__ == "__main__":
    main()
