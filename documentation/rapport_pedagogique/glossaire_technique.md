# Glossaire technique

## Cold-start

Estimation d’une annonce sans historique propre à l’hôte ou au logement.

## `price_clean`

Cible tarifaire représentant le prix affiché par nuitée.

## `name_clean`

Titre nettoyé de l’annonce. Conservé dans les données, mais exclu de l’architecture D200 finale.

## `description_clean`

Description originale nettoyée au niveau structurel.

## `description_nlp`

Version adaptée au NLP après neutralisation des blocs juridiques, URL, e-mails et autres éléments.

## TF-IDF

Représentation textuelle pondérant les termes selon leur fréquence dans un document et leur rareté dans le corpus.

## `min_df`

Nombre minimal de documents où un terme doit apparaître pour entrer dans le vocabulaire.

## `max_df`

Seuil maximal de fréquence permettant d’exclure les termes trop fréquents.

## Sparse Matrix

Matrice creuse contenant uniquement les valeurs non nulles.

## TruncatedSVD

Réduction linéaire de la représentation TF-IDF en composantes latentes.

## Early Fusion

Architecture concaténant séparément les caractéristiques tabulaires et textuelles pour produire une matrice unique avant le régresseur. Dans SmartRent : 74 caractéristiques tabulaires + 200 composantes SVD = 274 caractéristiques.

## HistGradientBoosting

Modèle d’arbres de décision optimisé par histogrammes et entraîné sur le jeu Train.

## MAE

Moyenne des écarts absolus entre les prix réels et les prix prédits, exprimée en euros par nuitée dans ce rapport.

## RMSE

Racine de la moyenne des carrés des erreurs, exprimée en euros par nuitée. Elle pénalise davantage les grandes erreurs que la MAE.

## R²

Proportion de variance observée expliquée par rapport à la moyenne des valeurs réelles. Elle peut être négative hors des conditions d’évaluation.

## Biais

Moyenne de `prix prédit - prix réel`, en euros par nuitée. Une valeur négative indique une sous-estimation moyenne.

## Train

Partition utilisée pour ajuster les préprocesseurs et entraîner les modèles.

## Validation

Partition utilisée pour sélectionner des configurations sans toucher au Test.

## Test

Partition finale utilisée pour mesurer les performances après sélection du modèle. Dans SmartRent, elle contient 6 048 annonces séparées des autres partitions par `host_id` ; son indépendance physique exhaustive n’est pas démontrée.
