# SmartRent — Rapport pédagogique scientifique

> **Statut du rapport** : rapport de synthèse fondé exclusivement sur les fichiers, sorties notebook, artefacts et application présents dans `E:\SmartRent_ColdStart_V2`. Les hypothèses et résultats non vérifiables sont signalés.

## 1. Présentation générale

SmartRent étudie l’estimation du prix affiché par nuitée pour une annonce Airbnb neuve à Paris. Le contexte est dit **cold-start** : aucune variable historique de l’hôte n’est utilisée. L’objectif est de construire une estimation à partir de caractéristiques observables au moment de la publication : capacité, localisation, type de logement, séjour minimal ou maximal, nombre de chambres, lits, salle de bain et description textuelle.

Le problème a été traité comme une régression supervisée avec pour cible `price_clean`, vérifiée comme représentant le prix affiché par nuitée dans les décisions du projet. L’application finale utilise une architecture **Early Fusion** : un prétraitement tabulaire produit 74 caractéristiques, une description nettoyée est transformée en 200 composantes SVD, puis les deux blocs sont concaténés en une matrice de 274 caractéristiques.

## 2. Contexte, problématique et objectif

### Objectif

Estimer le prix par nuitée d’une annonce neuve sans historique d’hôte.

### Variables exclues

- images ;
- ancienneté ou historique de l’hôte ;
- avis ;
- statut Superhost ;
- taux d’occupation ;
- variables explicites de disponibilité historique utilisées comme substituts de données historiques.

### Titre dans l’architecture finale

Le modèle final ne consomme pas `name_clean`. Cette décision découle des expériences textuelles : la description `description_nlp` constitue la branche retenue pour D200.

## 3. Présentation des données

### Source brute

Le fichier brut vérifié est `data/raw/listings.csv.gz`. Le Notebook 01 confirme 77 149 lignes et 90 colonnes. L’identifiant `id` est unique et `host_id` est présent. Parmi les variables textuelles du brut :

- `name` : 77 149 valeurs non nulles ;
- `description` : 273 valeurs manquantes ;
- `bedrooms` : 25 valeurs manquantes ;
- `beds` : 2 456 valeurs manquantes ;
- `bathrooms_text` : 49 valeurs manquantes ;
- `minimum_nights` : 118 valeurs manquantes ;
- `maximum_nights` : 118 valeurs manquantes.

Le brut contient également des variables historiques ou liées à l’hôte qui ne sont pas utilisées par l’architecture finale.

### Étapes de construction

| Étape | Taille vérifiée | Preuve |
|---|---:|---|
| Données brutes | 77 149 × 90 | Sortie du Notebook 01 |
| Candidat nettoyé | 40 347 × 79 | `data/interim/df_train_candidate_cleaned.parquet` |
| Dataset final tabulaire | 40 326 × 16 | `notebooks/data/processed/smartrent_eligible_final.parquet` |
| CSV NLP V2 | 40 326 × 17 | `smartrent_eligible_with_description_nlp_v2.csv` |

Entre le dataset candidat de 40 347 lignes et le dataset final de 40 326 lignes, 21 annonces ont été exclues selon une règle ciblée documentée dans le Notebook 04 : `bathroom_count == 0` et `bathrooms_text` manquant. Après application de cette règle, le Notebook 04 vérifie qu’aucun cas correspondant ne subsiste.

Cette règle est vérifiée comme étant celle effectivement appliquée. En revanche, les sources disponibles ne documentent pas une justification scientifique détaillée ni une décision individuelle pour chacune des 21 annonces. Les cas doivent donc être présentés comme une exclusion technique dont la justification reste insuffisante et qui doit être réexaminée au regard des décisions stratégiques sur les valeurs manquantes.

## 4. Nettoyage et préparation

### Nettoyage du prix

Le Notebook 02 traite les valeurs tarifaires et construit `price_clean`. Le modèle utilise uniquement cette cible.

### Nettoyage textuel

Deux fonctions sont définies dans l’application :

- `clean_text` : suppression des balises HTML, décodage des entités et normalisation des espaces ;
- `nlp_clean_v2` : neutralisation des blocs légaux, mentions administratives, URL, e-mails, caractères invisibles et séparateurs décoratifs.

Les tests vérifient que la reproduction de ces fonctions sur les 40 326 descriptions donne exactement la colonne `description_nlp` stockée.

### Valeurs manquantes

Le Notebook 05 vérifie que `name_clean` est complet sur les 40 326 annonces finales. Le préprocesseur tabulaire remplace les valeurs numériques absentes par la médiane et utilise un indicateur spécifique pour `bathroom_count`. Les données catégorielles sont imputées par la catégorie la plus fréquente et encodées par One-Hot Encoding.

Une règle ciblée a également retiré 21 annonces pour lesquelles `bathroom_count` valait zéro alors que `bathrooms_text` était manquant. Cette règle est effectivement appliquée dans le Notebook 04, mais sa justification scientifique détaillée n’est pas démontrée par les fichiers disponibles. Les cas sont donc à réexaminer au regard des décisions stratégiques sur les valeurs manquantes : l’absence du texte peut accompagner une donnée réellement inconnue, une salle de bain partagée ou une situation particulière.

## 5. Partitions

Les partitions vérifiées sont :

| Partition | Nombre d’annonces |
|---|---:|
| Train | 28 242 |
| Validation | 6 036 |
| Test | 6 048 |

La séparation est réalisée par la variable `host_id` dans le protocole manifesté. Le Test contient 6 048 annonces séparées des autres partitions par propriétaire. Aucun `host_id` commun n’est vérifié entre Train, Validation et Test. Cette séparation garantit donc une séparation par propriétaire, mais pas une indépendance physique exhaustive des logements : les identifiants disponibles permettent d’identifier les annonces, mais aucun identifiant vérifié ne permet de résoudre avec certitude plusieurs annonces représentant le même logement physique.

## 6. Prétraitement tabulaire

Le préprocesseur du Notebook 09 contient :

- imputation numérique par médiane ;
- indicateur explicite de salle de bain manquante ;
- imputation catégorielle par valeur la plus fréquente ;
- One-Hot Encoding ;
- traitement des catégories inconnues avec `handle_unknown="ignore"`.

Il produit **74 caractéristiques**. Les variables numériques conservées sont au nombre de huit ; les trois variables catégorielles produisent les autres caractéristiques après encodage.

## 7. Prétraitement textuel

### TF-IDF

Le fichier TF-IDF retenu utilise `min_df=2`, avec :

- `ngram_range=(1,2)` ;
- minuscules ;
- TF sous-linéaire ;
- normalisation L2 ;
- IDF activée ;
- `max_df=0.98` ;
- `dtype=float32`.

Le vecteur final contient 88 959 termes pour la description. Ce choix a été effectué après une comparaison structurelle Train uniquement, non après une comparaison prédictive sur le Test.

### TruncatedSVD

Le SVD ajuste 200 composantes sur les représentations TF-IDF du Train. Les artefacts contiennent également des dimensions 50 et 100 obtenues dans des expérimentations antérieures.

Pour la description retenue :

- 50 composantes expliquent cumulativement 9,404 % ;
- 100 composantes expliquent cumulativement 13,657 % ;
- 200 composantes expliquent cumulativement 19,405 %.

Ces pourcentages proviennent du métadonnées SVD disponibles. Ils ne constituent pas une métrique prédictive.

## 8. Expérimentations réalisées

### Notebook 07 — Modélisation tabulaire

Le Notebook 07 compare des baselines tabulaires. Les sorties disponibles comprennent Ridge, Dummy/Median, HistGradientBoosting, Random Forest et ExtraTrees.

Résultats de validation tabulaire vérifiés dans le Notebook 09 :

| Modèle | MAE | RMSE | R² | Biais |
|---|---:|---:|---:|---:|
| B0 Ridge | 128,7635 | 283,9420 | 0,4131 | −3,9722 |
| B0 HGB | 111,7743 | 263,3526 | 0,4952 | −3,0099 |

La régression HGB obtient un meilleur compromis selon les métriques de validation disponibles.

### Notebook 08 — Modélisation textuelle

Le Notebook 08 compare TF-IDF seul et TruncatedSVD avec Ridge et HistGradientBoosting.

Principales observations vérifiées :

- TF-IDF description + Ridge : MAE 156,9861 €, RMSE 322,4711 €, R² 0,2431 ;
- TF-IDF titre + Ridge : MAE 163,9166 €, RMSE 335,8493 €, R² 0,1789 ;
- SVD description 200 + Ridge : MAE 158,6538 €, RMSE 333,7205 €, R² 0,1893 ;
- SVD description 200 + HGB : MAE 160,1323 €, RMSE 333,4834 €, R² 0,1905 ;
- SVD combiné titre + description 200 + Ridge : MAE 153,5154 €, RMSE 329,2734 €, R² 0,2108.

Ces résultats sont historiques et issus de la partition de validation. Ils ne doivent pas être confondus avec le test final.

### Notebook 09 — Early Fusion

Le Notebook 09 produit une matrice tabulaire de 74 caractéristiques, une branche texte de 50, 100 ou 200 dimensions, et différentes fusions.

Résultats de validation vérifiés :

| Configuration | Détail | MAE | RMSE | R² | Biais |
|---|---|---:|---:|---:|---:|
| B0 Tabulaire | 74 | 111,7743 | 263,3526 | 0,4952 | −3,0099 |
| T200 HGB | titre, 200 | 113,4259 | 268,3532 | 0,4758 | −4,3445 |
| D200 Ridge | description, 200 | 127,0319 | 280,9300 | 0,4255 | −4,5032 |
| D200 HGB | description, 200 | 110,5461 | 269,5909 | 0,4710 | −6,2033 |
| F200 HGB | titre + description | 111,3877 | 268,6719 | 0,4746 | −5,9858 |

Dans les 20 configurations du Notebook 09 — 10 configurations croisées avec Ridge et HistGradientBoosting — D200 HGB obtient la meilleure MAE de Validation : 110,5461 €. Cette affirmation est limitée au périmètre du Notebook 09. Son RMSE et son R² ne sont pas les meilleurs de cette comparaison : le modèle tabulaire seul obtient respectivement 263,3526 € et 0,4952 sur Validation.

### Notebook 10 — MLP

Quatre MLP sont vérifiés sur Validation :

| Modèle | Caractéristiques | MAE | RMSE | R² | Biais |
|---|---:|---:|---:|---:|---:|
| MLP tabulaire | 74 | 107,5307 | 276,2849 | 0,4444 | −36,5324 |
| MLP description 200 | 274 | 111,5221 | 273,8724 | 0,4540 | −25,5325 |
| MLP combiné 100 | 274 | 110,7951 | 278,3770 | 0,4359 | −23,9684 |
| MLP combiné 200 | 474 | 112,8073 | 259,5548 | 0,5096 | −25,7158 |

Les quatre MLP constituent une campagne distincte du Notebook 10 : ils utilisent la même partition Validation de 6 036 annonces que la campagne du Notebook 09, mais ne font pas partie des 20 configurations de cette dernière.

MLP_TABULAR obtient une MAE de 107,5307 €, inférieure à celle de D200 HGB sur cette même partition Validation. MLP_COMBINED200 obtient le meilleur RMSE, 259,5548 €, et le meilleur R², 0,5096, parmi les MLP disponibles.

Ces résultats ne doivent pas être utilisés pour constituer un classement global artificiel entre les expérimentations. Ils sont conservés comme résultats distincts de la campagne MLP, sur Validation uniquement.

## 9. Architecture finale retenue

L’architecture opérationnelle retenue est HGB D200 — Early Fusion.

```text
11 variables tabulaires brutes
        ↓
Préprocesseur entraîné
        ↓
74 caractéristiques tabulaires

description_clean
        ↓
Nettoyage nlp_clean_v2
        ↓
TF-IDF ajusté sur Train
        ↓
TruncatedSVD à 200 composantes ajusté sur Train
        ↓
200 caractéristiques textuelles

74 + 200
        ↓
Matrice de 274 caractéristiques
        ↓
HistGradientBoostingRegressor
        ↓
Prix affiché estimé par nuitée
```

L’application charge quatre artefacts : préprocesseur tabulaire, TF-IDF, SVD et HistGradientBoosting. Elle appelle uniquement `transform` et `predict`, sans ajustement ni entraînement.

Dans le périmètre documenté du Notebook 09, D200 HGB est la configuration HGB à la meilleure MAE sur Validation : 110,5461 €. Cette mesure explique son statut de modèle opérationnel retenu pour l’application, avec les limites suivantes :

- elle ne signifie pas que D200 HGB est meilleur dans toutes les campagnes ;
- elle ne signifie pas que D200 HGB est meilleur sur toutes les métriques ;
- elle ne signifie pas que MLP_TABULAR ou MLP_COMBINED200 sont exclus d’éventuelles réévaluations futures ;
- elle ne remplace pas l’évaluation indépendante du Test.

## 10. Évaluation finale du Test

Le Notebook 11 charge le modèle D200 HGB déjà entraîné et évalue la partition Test de 6 048 annonces. Cette partition est séparée des autres partitions par `host_id`. Aucun entraînement ni nouvel ajustement n’est effectué.

Résultats vérifiés dans le Notebook 11 et dans `synthese_evaluation.json` :

| Métrique | Valeur |
|---|---:|
| Nombre d’annonces | 6 048 |
| MAE | 115,7193 € |
| RMSE | 401,8962 € |
| R² | 0,3138 |
| Biais | −17,3537 € |

Le biais négatif représente une sous-estimation moyenne.

### Analyse par tranche de prix

| Tranche | Nombre | MAE | RMSE | Biais |
|---|---:|---:|---:|---:|
| Moins de 100 € | 768 | 50,22 € | 72,66 € | +47,64 € |
| 100–200 € | 2 025 | 55,93 € | 73,32 € | +47,28 € |
| 200–300 € | 1 440 | 65,82 € | 91,31 € | +33,06 € |
| 300–500 € | 1 065 | 107,71 € | 141,26 € | −1,19 € |
| 500–1 000 € | 557 | 244,94 € | 302,50 € | −157,91 € |
| Plus de 1 000 € | 193 | 1 047,28 € | 2 132,54 € | −1 013,79 € |

Les logements à très haut prix sont fortement sous-estimés et dominent le RMSE.

Le Notebook 11 ne démontre pas une indépendance physique exhaustive des logements : aucune clé vérifiée ne permet d’exclure qu’une même résidence physique puisse être représentée par plusieurs annonces réparties entre les partitions.

### Analyse par type de chambre

| Type | Nombre | MAE | RMSE | Biais |
|---|---:|---:|---:|---:|
| Entire home/apt | 5 476 | 120,21 € | 420,41 € | −21,19 € |
| Private room | 553 | 73,09 € | 126,99 € | +17,81 € |
| Shared room | 19 | 63,54 € | 70,85 € | +63,38 € |

### Quartiers

Les effectifs sont disponibles pour 20 quartiers. Les segments les plus difficiles comprennent Élysée et Palais-Bourbon sur des prix moyens élevés, avec des RMSE très importants liés à quelques erreurs extrêmes. Ces résultats doivent être lus avec prudence : certains segments ont peu d’observations.

## 11. Application Streamlit

L’application contient quatre pages :

1. Accueil et estimation ;
2. Résultat ;
3. Carte de Paris ;
4. À propos.

### Architecture modulaire

- `src/artifacts.py` : chargement avec cache des quatre artefacts ;
- `src/tabular.py` : construction exacte de la ligne tabulaire ;
- `src/text.py` : nettoyage et préparation NLP ;
- `src/inference.py` : transform TF-IDF, transform SVD, concaténation et prédiction ;
- `src/validation.py` : contrôles de saisie ;
- `src/geo.py` : quartier, coordonnées et centroïdes ;
- `src/map.py` : cartes Folium ;
- `src/ui.py` : interface commune ;
- `src/formatting.py` : présentation des prix.

### Cache et chargement

Les artefacts sont chargés une fois grâce au cache Streamlit. Aucune donnée saisie n’est envoyée à un serveur externe ; l’inférence est locale.

### Géographie

- GeoJSON officiel Open Data Paris avec 20 entités ;
- centroïdes calculés sur les 40 326 annonces ;
- fond de plan OpenStreetMap ;
- aucune clé privée ou jeton.

### Tests

La lecture des sept fichiers de tests identifie 103 fonctions de test :

- test_artifacts : 11 ;
- test_inference : 13 ;
- test_map : 23 ;
- test_pages : 17 ;
- test_tabular : 8 ;
- test_text : 16 ;
- test_validation : 15.

Le rapport ne doit pas confondre la réussite de ces tests avec une validation scientifique du modèle : les tests vérifient les artefacts, l’interface, la reproduction de prédictions de référence et la robustesse technique.

## 12. Difficultés rencontrées

1. Interruption de l’encodage Granite ;
2. risque de fuite lié aux variables historiques ;
3. nécessité de séparer les propriétaires ;
4. présence de descriptions vides ;
5. forte disparité des prix ;
6. erreurs extrêmes susceptibles d’influencer le RMSE ;
7. ancienne architecture image/Deep Learning devenue historique ;
8. absence d’une preuve complète d’indépendance physique exhaustive ;
9. documentation de l’ancien test 1 327 annonces à ne pas confondre avec le Test final.

## 13. Limites scientifiques

- l’indépendance par hôte est vérifiée, mais aucune indépendance physique exhaustive des logements n’est démontrée ;
- les métriques historiques peuvent provenir de partitions différentes ;
- la comparaison D200 HGB sur Validation ne garantit pas le résultat sur Test ;
- le Test est utilisé uniquement pour l’évaluation finale et ne doit pas servir à régler le modèle ;
- le R² final de 0,3138 reste modéré ;
- RMSE fortement sensible aux logements très chers ;
- aucun intervalle de confiance n’est fourni ;
- aucune généralisation hors Paris n’est démontrée ;
- la sous-estimation des logements haut de gamme doit être analysée avec prudence.

## 14. Perspectives

Les améliorations possibles devront faire l’objet d’une autorisation distincte :

- nouvelle validation indépendante réelle ;
- séparation renforcée par logement ;
- modélisation de l’incertitude ;
- audit plus précis des extrêmes ;
- comparaison de segments ;
- amélioration de la représentation textuelle ;
- calibration des prédictions ;
- extension géographique validée.

## 15. Conclusion

SmartRent a évolué d’une expérimentation intégrant plusieurs variables, images et modèles vers une architecture tabulaire-textuelle froide. L’architecture opérationnelle utilise 74 variables tabulaires, une description de 200 composantes SVD et HGB. Dans le périmètre du Notebook 09, elle obtient une MAE de validation de 110,55 € ; les MLP du Notebook 10 constituent une campagne distincte. La campagne du Notebook 11 obtient une MAE Test de 115,72 €.

Les résultats sont cohérents mais ne constituent pas une validation parfaite : le R² Test est de 0,3138, le biais est négatif et les logements très chers provoquent un RMSE élevé. Le rapport doit donc présenter le modèle comme expérimental et lisible, mais pas comme une estimation sans incertitude.

## 16. Glossaire

Voir [`glossaire_technique.md`](glossaire_technique.md).
