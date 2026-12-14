# Matrice de traçabilité

| Conclusion | Source principale | Limite de vérification |
|---|---|---|
| Brut : 77 149 × 90 | Notebook 01 | Sortie enregistrée |
| Candidat : 40 347 × 79 | JSON global et Notebook 04 | Liste exacte des 21 exclusions non reconstruite |
| Final : 40 326 × 16 | `smartrent_eligible_final.parquet` | Vérifié par rapport JSON |
| V2 : 40 326 × 17 | CSV V2 et audit JSON | 914 descriptions vides documentées |
| Train : 28 242 | `split_assignments.parquet` | Vérifié |
| Validation : 6 036 | `split_assignments.parquet` | Vérifié |
| Test : 6 048 | `split_assignments.parquet` | Vérifié |
| TF-IDF description : 88 959 termes | Campagne TF-IDF, `min_df=2` | Ajustement effectué uniquement sur Train |
| SVD description : 200 | Campagne SVD | Ajustement documenté sur Train |
| D200 HGB : 274 caractéristiques | Notebook 09 | 74 tabulaires + 200 texte |
| Validation D200 : MAE 110,55 € | `validation_metrics.csv` | Partition Validation |
| Test D200 : MAE 115,72 € | Notebook 11 et JSON final | 6 048 annonces |
| Test D200 : RMSE 401,90 € | Notebook 11 | Sensible aux extrêmes |
| Test D200 : R² 0,3138 | Notebook 11 | Vérifié |
| Test D200 : biais −17,35 € | Notebook 11 | Vérifié |
| Application : 4 pages | `app/Home.py` et dossiers `app/pages` | Vérifié par lecture |
| 103 tests définis | 7 fichiers `tests/test_*.py` | Le succès à l’exécution dépend du dernier rapport pytest |
| Historique Granite | Checkpoint Granite | Encodage interrompu à 8 000 lignes |
