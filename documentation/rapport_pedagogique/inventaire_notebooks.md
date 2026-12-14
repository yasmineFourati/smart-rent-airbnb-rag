# Inventaire des notebooks

| Notebook | Rôle | Objectif | Entrées principales | Sorties / artefacts | Méthodes | État |
|---|---|---|---|---|---|---|
| `01_audit_preliminaire_donnees.ipynb` | Audit initial | Examiner le brut | `data/raw/listings.csv.gz` | Diagnostic en mémoire | audit descriptif, qualité, doublons | Exploratoire/corrigé |
| `02_data_cleaning.ipynb` | Nettoyage | Créer les variables nettoyées | listings brut | candidat `df_train_candidate_cleaned.parquet`, analyses extrêmes | nettoyage HTML/textes, prix, audit extrêmes | Historique/expérimental |
| `03_eda.ipynb` | EDA | Comprendre les distributions | candidat nettoyé | sorties de visualisation | statistiques descriptives | Exploratoire |
| `04_reconciliation_dataset_eligible.ipynb` | Réconciliation | Construire une population éligible | candidat + registres historiques | `smartrent_eligible_*` | contrôle IDs/prix/alertes | Final intermédiaire |
| `05_tabular_preprocessing.ipynb` | Prétraitement tabulaire | Préparer les 11 variables | dataset final | pipelines, analyses | imputation, One-Hot, MissingIndicator | Final intermédiaire |
| `06_text_preprocessing.ipynb` | Prétraitement texte | Nettoyer et représenter les textes | dataset V2 | TF-IDF, SVD, historiques embeddings | TF-IDF, SVD, tests MiniLM/Granite | Mixte ; historique + TF-IDF |
| `07_tabular_modeling.ipynb` | Modélisation tabulaire | Comparer les baselines | dataset final, splits | modèles et métriques | Ridge, HGB, Random Forest, ExtraTrees | Expérimental |
| `08_text_modeling.ipynb` | Modélisation texte | Comparer titre/description | TF-IDF/SVD | 21 modèles textuels environ | Ridge, HGB | Expérimental |
| `09_multimodal_early_fusion.ipynb` | Fusion précoce | Comparer tabulaire, texte et fusion | final, TF-IDF, SVD, splits | modèles 20 configurations | Ridge, HGB, Early Fusion | Source du modèle final |
| `10_deep_learning_mlp_svd.ipynb` | Deep Learning | Comparer MLP tabulaire/textuel | SVD, tabulaire, splits | modèles `.pt`, historiques, métriques | MLP, HuberLoss, AdamW | Expérimental |
| `11_final_test_evaluation.ipynb` | Évaluation finale | Mesurer D200 HGB sur Test | dataset V2, splits, artefacts D200 | 7 fichiers d’évaluation | MAE, RMSE, R², biais, segments | Final/évaluation |

## Bibliothèques principales

Les notebooks utilisent principalement :

- pandas, NumPy ;
- SciPy sparse ;
- scikit-learn ;
- joblib ;
- PyTorch dans le Notebook 10 ;
- Sentence Transformers dans les anciennes cellules historiques ;
- Streamlit séparément dans l’application.
