
from pathlib import Path
from datetime import datetime
import json
import gc
import sys

import numpy as np
import scipy
from scipy import sparse
import sklearn
import joblib

from sklearn.decomposition import TruncatedSVD


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(r"E:\SmartRent_ColdStart_V2")

TFIDF_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "tfidf_campaign"
    / "run_20261210_152607_438156"
)

PARTITIONS = ["train", "validation", "test"]

EXPECTED_ROWS = {
    "train": 28242,
    "validation": 6036,
    "test": 6048
}

CANDIDATE_DIMS = [50, 100, 200]

MAX_COMPONENTS = 200

RANDOM_STATE = 42
N_ITER = 7


# ============================================================
# 2. CHARGEMENT ET CONTROLE DES MATRICES TF-IDF
# ============================================================

def load_branch(branch):

    print(f"\nChargement de la branche : {branch}")

    matrices = {}

    expected_features = None

    for partition in PARTITIONS:

        file_path = (
            TFIDF_DIR
            / f"tfidf_{branch}_{partition}.npz"
        )

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        matrix = sparse.load_npz(file_path)

        matrix = matrix.tocsr()

        if matrix.shape[0] != EXPECTED_ROWS[partition]:
            raise ValueError(
                f"Nombre de lignes incorrect : {partition}"
            )

        if expected_features is None:
            expected_features = matrix.shape[1]

        elif matrix.shape[1] != expected_features:
            raise ValueError(
                "Nombre de colonnes incohérent."
            )

        if matrix.shape[1] <= MAX_COMPONENTS:
            raise ValueError(
                "Nombre de features insuffisant pour SVD."
            )

        matrix = matrix.astype(np.float32, copy=False)

        matrices[partition] = matrix

        print(
            f"{partition}: "
            f"shape={matrix.shape}, "
            f"nnz={matrix.nnz:,}, "
            f"dtype={matrix.dtype}"
        )

    return matrices


# ============================================================
# 3. APPLICATION DE LA SVD
# ============================================================

def run_svd_branch(branch, output_dir):

    print("\n" + "=" * 60)
    print(f"SVD : {branch.upper()}")
    print("=" * 60)

    matrices = load_branch(branch)

    svd = TruncatedSVD(
        n_components=MAX_COMPONENTS,
        algorithm="randomized",
        n_iter=N_ITER,
        random_state=RANDOM_STATE
    )

    # FIT EXCLUSIVEMENT SUR TRAIN

    print("\nAjustement SVD sur Train...")

    train_reduced = svd.fit_transform(
        matrices["train"]
    ).astype(np.float32)

    # TRANSFORMATION VALIDATION ET TEST

    print("Transformation Validation...")

    validation_reduced = svd.transform(
        matrices["validation"]
    ).astype(np.float32)

    print("Transformation Test...")

    test_reduced = svd.transform(
        matrices["test"]
    ).astype(np.float32)

    reduced = {
        "train": train_reduced,
        "validation": validation_reduced,
        "test": test_reduced
    }

    # CONTROLE DES SORTIES

    for partition, array in reduced.items():

        expected_shape = (
            EXPECTED_ROWS[partition],
            MAX_COMPONENTS
        )

        if array.shape != expected_shape:
            raise ValueError(
                f"Shape incorrecte : {partition}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"Valeurs non finies : {partition}"
            )

        print(
            f"{partition}: "
            f"shape={array.shape}, "
            f"dtype={array.dtype}"
        )

    # SAUVEGARDE DU MODELE

    model_path = (
        output_dir
        / f"svd_{branch}_200.joblib"
    )

    joblib.dump(svd, model_path, compress=3)

    # SAUVEGARDE DES MATRICES

    for partition, array in reduced.items():

        output_path = (
            output_dir
            / f"{branch}_{partition}_svd200.npy"
        )

        np.save(
            output_path,
            array,
            allow_pickle=False
        )

    # VARIANCE EXPLIQUEE

    variance = svd.explained_variance_ratio_

    variance_results = {}

    print("\nVariance expliquée cumulée :")

    for k in CANDIDATE_DIMS:

        cumulative = float(
            np.sum(variance[:k])
        )

        variance_results[str(k)] = cumulative

        print(
            f"{k} composantes : "
            f"{cumulative:.6%}"
        )

    # METADONNEES DE LA BRANCHE

    branch_metadata = {

        "input_features": int(
            matrices["train"].shape[1]
        ),

        "n_components": MAX_COMPONENTS,

        "candidate_dimensions": CANDIDATE_DIMS,

        "variance_explained_cumulative":
            variance_results,

        "fit_partition": "train",

        "random_state": RANDOM_STATE,

        "n_iter": N_ITER,

        "output_dtype": "float32",

        "output_shapes": {
            p: list(reduced[p].shape)
            for p in PARTITIONS
        }
    }

    del matrices
    del reduced
    del svd

    gc.collect()

    return branch_metadata


# ============================================================
# 4. EXECUTION DE LA CAMPAGNE
# ============================================================

def main():

    print("=" * 60)
    print("SMARTRENT — CAMPAGNE SVD TF-IDF")
    print("=" * 60)

    print("Python :", sys.version.split()[0])
    print("NumPy :", np.__version__)
    print("SciPy :", scipy.__version__)
    print("Scikit-learn :", sklearn.__version__)

    if not TFIDF_DIR.exists():
        raise FileNotFoundError(
            f"Dossier TF-IDF introuvable : {TFIDF_DIR}"
        )

    metadata_path = TFIDF_DIR / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as f:

        source_metadata = json.load(f)

    # Nouveau dossier indépendant

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "svd_campaign"
        / f"run_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\nDossier de sortie :")
    print(output_dir)

    results = {}

    # BRANCHE TITRE

    results["title"] = run_svd_branch(
        "title",
        output_dir
    )

    # BRANCHE DESCRIPTION

    results["description"] = run_svd_branch(
        "description",
        output_dir
    )

    # METADONNEES GENERALES

    campaign_metadata = {

        "project": "SmartRent Cold-Start Airbnb",

        "created_at": datetime.now().isoformat(),

        "source_tfidf_directory": str(TFIDF_DIR),

        "source_tfidf_metadata": source_metadata,

        "partitions": EXPECTED_ROWS,

        "candidate_dimensions": CANDIDATE_DIMS,

        "strategy": (
            "SVD 200D ajustée sur Train uniquement. "
            "Les dimensions 50D et 100D sont obtenues "
            "par conservation des premières composantes."
        ),

        "branches": results,

        "predictive_model_training": False,

        "source_tfidf_modified": False
    }

    metadata_output = (
        output_dir / "metadata.json"
    )

    with open(
        metadata_output,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            campaign_metadata,
            f,
            ensure_ascii=False,
            indent=4
        )

    # VERIFICATION DES ARTEFACTS

    print("\nVérification finale des fichiers...")

    for branch in ["title", "description"]:

        model_path = (
            output_dir
            / f"svd_{branch}_200.joblib"
        )

        joblib.load(model_path)

        for partition in PARTITIONS:

            array_path = (
                output_dir
                / f"{branch}_{partition}_svd200.npy"
            )

            array = np.load(
                array_path,
                mmap_mode="r",
                allow_pickle=False
            )

            expected_shape = (
                EXPECTED_ROWS[partition],
                MAX_COMPONENTS
            )

            if array.shape != expected_shape:
                raise ValueError(
                    f"Erreur de rechargement : {array_path}"
                )

    print("\n" + "=" * 60)
    print("CAMPAGNE SVD TERMINEE AVEC SUCCES")
    print("=" * 60)

    print("Dossier :", output_dir)

    print("\nAucun modèle prédictif entraîné.")
    print("Artefacts TF-IDF sources non modifiés.")


if __name__ == "__main__":
    main()
