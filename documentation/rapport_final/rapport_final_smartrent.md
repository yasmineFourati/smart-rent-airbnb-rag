# Page de garde

<div class="cover">

# SmartRent — Cold-Start Airbnb

## Rapport scientifique et pédagogique

**Estimation du prix affiché par nuitée à Paris pour une annonce neuve**

Projet académique de Data Science et Intelligence Artificielle

Architecture opérationnelle : HGB D200 — Early Fusion

2026

</div>

<div class="page-break"></div>

# Sommaire

- [Résumé](#2-resume)
- [1. Introduction générale et contexte](#1-introduction-generale-et-contexte)
- [2. Problématique et objectifs](#2-problematique-et-objectifs)
- [3. Présentation des données et du scénario Cold-Start](#3-presentation-des-donnees-et-du-scenario-cold-start)
- [4. Audit, nettoyage et préparation des données](#4-audit-nettoyage-et-preparation-des-donnees)
- [5. Analyse des variables et ingénierie des caractéristiques](#5-analyse-des-variables-et-ingenierie-des-caracteristiques)
- [6. Traitement des données textuelles : TF-IDF et SVD](#6-traitement-des-donnees-textuelles-tf-idf-et-svd)
- [7. Protocole expérimental et partitions](#7-protocole-experimental-et-partitions)
- [8. Expérimentations et comparaison des modèles](#8-experimentations-et-comparaison-des-modeles)
- [9. Justification de l’architecture opérationnelle D200 HGB](#9-justification-de-larchitecture-operationnelle-d200-hgb)
- [10. Évaluation du modèle sur le Test](#10-evaluation-du-modele-sur-le-test)
- [11. Analyse détaillée des erreurs et des tranches de prix](#11-analyse-detaillee-des-erreurs-et-des-tranches-de-prix)
- [12. Application Streamlit](#12-application-streamlit)
- [13. Difficultés rencontrées](#13-difficultes-rencontrees)
- [14. Limites méthodologiques et scientifiques](#14-limites-methodologiques-et-scientifiques)
- [15. Perspectives d’amélioration](#15-perspectives-damelioration)
- [16. Conclusion générale](#16-conclusion-generale)
- [Annexe A — Glossaire technique](#annexe-a-glossaire-technique)
- [Annexe B — Traçabilité des sources](#annexe-b-tracabilite-des-sources)

<div class="page-break"></div>

# Résumé

SmartRent étudie l’estimation du prix affiché par nuitée d’une annonce Airbnb neuve à Paris, dans un contexte de cold-start. Le modèle ne dispose donc pas d’historique d’hôte : ancienneté, avis, statut Superhost, occupation et données historiques similaires ne sont pas utilisées.

Le projet utilise un dataset final de 40 326 annonces. Les données sont séparées en trois partitions : 28 242 annonces d’entraînement, 6 036 de validation et 6 048 de test. Cette séparation utilise `host_id` et aucune valeur commune d’hôte n’est vérifiée entre les partitions. Elle ne démontre pas une indépendance physique exhaustive des logements.

L’architecture opérationnelle retenue est **D200 HGB**, basée sur une fusion précoce :

- 74 caractéristiques tabulaires ;
- une description nettoyée transformée par TF-IDF ;
- une réduction TruncatedSVD à 200 composantes ;
- une matrice finale de 274 caractéristiques ;
- un `HistGradientBoostingRegressor`.

Dans les 20 configurations du Notebook 09, D200 HGB obtient la meilleure MAE de validation : 110,5461 €. Ce résultat ne signifie pas que D200 est meilleur dans toutes les campagnes ni sur toutes les métriques. Dans la campagne distincte du Notebook 10, MLP_TABULAR obtient une MAE de validation de 107,5307 €.

Le Notebook 11 évalue D200 HGB sans réentraînement sur la partition Test. Les métriques vérifiées sont :

| Métrique | Résultat Test |
|---|---:|
| Nombre d’annonces | 6 048 |
| MAE | 115,7193275 € |
| RMSE | 401,8961970 € |
| R² | 0,3138053 |
| Biais | -17,3536681 € |

Le biais négatif correspond à une sous-estimation moyenne. Les logements à très haut prix concentrent les plus grandes erreurs : la tranche supérieure à 1 000 € présente une MAE de 1 047,2803 € et un RMSE de 2 132,5364 € sur 193 annonces Test.

L’application Streamlit propose quatre pages : estimation, résultat, carte de Paris et présentation scientifique. Elle charge les artefacts existants en lecture seule et applique le préprocesseur tabulaire, TF-IDF, SVD et le modèle HGB sans réentraînement.

<div class="page-break"></div>

# 1. Introduction générale et contexte

Les plateformes locatives publiques fournissent de nombreuses informations sur les annonces, les caractéristiques des logements, les propriétaires et les avis. Lorsqu’un nouvel hôte publie une annonce, une partie importante de cette information historique n’existe pas encore.

SmartRent s’inscrit dans ce contexte. Le problème est formulé comme une estimation supervisée du prix affiché par nuitée à partir de données disponibles au moment de la publication.

Le projet distingue trois périodes méthodologiques :

1. l’audit et le nettoyage des données ;
2. les expérimentations sur les représentations tabulaires et textuelles ;
3. la construction d’une application permettant une estimation locale.

Plusieurs orientations historiques ont été étudiées, notamment des représentations textuelles, des embeddings sémantiques, des approches multimodales et un MLP. Seule l’architecture tabulaire-textuelle validée comme modèle opérationnel est intégrée à l’application finale.

# 2. Problématique et objectifs

## 2.1 Formulation scientifique

La variable cible est `price_clean`, définie comme le prix affiché par nuitée.

Le modèle apprend une relation entre :

- 11 variables tabulaires ;
- une description textuelle nettoyée ;
- la cible tarifaire.

Les variables historiques de l’hôte et les images sont exclues du scénario final.

## 2.2 Objectifs principaux

- comprendre la structure et la qualité du jeu de données ;
- nettoyer les valeurs tarifaires et textuelles ;
- conserver les titres et descriptions ;
- construire des partitions froides ;
- comparer plusieurs représentations ;
- sélectionner une architecture opérationnelle ;
- évaluer l’erreur sur le Test ;
- fournir une interface locale d’estimation ;
- documenter les limites scientifiques.

## 2.3 Hypothèses et limites

Les données ne démontrent pas que chaque annonce correspond à un logement physique unique. Une annonce peut représenter une nouvelle entrée dans les données sans que l’existence de logements similaires ou partageant des caractéristiques soit entièrement résolue.

Les partitions sont construites par propriétaire. Cette séparation réduit le risque de fuite directe entre annonces d’un même hôte, mais elle ne garantit pas l’indépendance physique exhaustive.

# 3. Présentation des données et du scénario Cold-Start

## 3.1 Source brute

Le fichier brut vérifié est `data/raw/listings.csv.gz`.

| Élément | Dimension vérifiée |
|---|---:|
| Annonces brutes | 77 149 |
| Colonnes brutes | 90 |

Le brut contient `id`, `host_id`, `name`, `description`, les caractéristiques du logement, les coordonnées, les types de propriété, les conditions de séjour et les variables historiques.

## 3.2 Dataset final

La population finale vérifiée contient 40 326 annonces et 16 colonnes.

Les identifiants sont :

- `id` ;
- `host_id`.

Les variables tabulaires sont :

- `accommodates` ;
- `latitude` ;
- `longitude` ;
- `bedrooms` ;
- `beds` ;
- `bathroom_count` ;
- `minimum_nights` ;
- `maximum_nights` ;
- `neighbourhood_cleansed` ;
- `property_type` ;
- `room_type`.

Les variables textuelles conservées sont `name_clean` et `description_clean`. La version NLP de la description est `description_nlp`.

## 3.3 Scénario Cold-Start

Le scénario exclut les variables d’historique d’hôte. L’application reçoit les caractéristiques saisies par l’utilisateur : localisation, capacité, caractéristiques physiques, conditions de séjour et description.

Le titre n’est pas utilisé par l’architecture opérationnelle D200. La description est la seule représentation textuelle consommée.

# 4. Audit, nettoyage et préparation des données

## 4.1 Passage du brut au dataset candidat

Le dataset candidat nettoyé contient 40 347 annonces et 79 colonnes.

Le passage de 40 347 à 40 326 correspond à l’exclusion de 21 annonces.

## 4.2 Règle appliquée aux 21 exclusions

Le Notebook 04 applique explicitement la règle :

```text
bathroom_count == 0
ET bathrooms_text manquant
```

Cette règle retire 21 annonces. Elle est vérifiée comme étant celle effectivement appliquée.

Sa justification scientifique individuelle n’est pas établie dans les sources disponibles. Les 21 cas doivent être réexaminés au regard des décisions stratégiques sur les valeurs manquantes. Une valeur zéro peut traduire une donnée absente, une salle de bain partagée ou une autre situation particulière.

Cette règle ne doit pas être présentée comme une suppression automatique validée sur une base statistique.

## 4.3 Cible tarifaire

`price_clean` est la cible officielle. Elle représente le prix affiché par nuitée.

Le Notebook 02 distingue les valeurs de devis, les valeurs totales et le prix par nuitée. La cible retenue est celle validée comme prix public par nuitée.

## 4.4 Nettoyage textuel

La chaîne textuelle vérifiée comprend :

- décodage des entités HTML ;
- suppression des balises ;
- normalisation des espaces ;
- neutralisation de blocs légaux ;
- neutralisation des mentions administratives ;
- neutralisation des URL ;
- neutralisation des adresses électroniques ;
- remplacement de caractères Unicode invisibles ;
- neutralisation des séparateurs décoratifs.

La version finale utilisée est V2. Les audits vérifient que les 40 326 lignes sont conservées.

# 5. Analyse des variables et ingénierie des caractéristiques

## 5.1 Variables numériques

Les huit variables numériques sont :

- `accommodates` ;
- `latitude` ;
- `longitude` ;
- `bedrooms` ;
- `beds` ;
- `bathroom_count` ;
- `minimum_nights` ;
- `maximum_nights`.

Le préprocesseur tabulaire utilise une imputation par médiane pour les valeurs numériques manquantes.

## 5.2 Variables catégorielles

Les trois variables catégorielles sont :

- `neighbourhood_cleansed` ;
- `property_type` ;
- `room_type`.

Les valeurs catégorielles absentes sont imputées par la catégorie la plus fréquente. One-Hot Encoding transforme les catégories en variables binaires.

Le préprocesseur produit 74 caractéristiques tabulaires.

## 5.3 Indicateur de salle de bain

Une branche `MissingIndicator` conserve explicitement l’information indiquant que `bathroom_count` était absent. L’application continue à traiter une salle de bain inconnue comme une valeur imputée plutôt que comme une suppression de l’annonce.

## 5.4 Variables exclues

Les éléments suivants ne participent pas à l’architecture finale :

- les images ;
- les variables historiques de l’hôte ;
- les informations d’ancienneté ;
- les avis ;
- l’activité ou l’occupation historique ;
- les données historiques de disponibilité ;
- le titre `name_clean`.

# 6. Traitement des données textuelles : TF-IDF et SVD

## 6.1 TF-IDF

La campagne TF-IDF compare les valeurs de `min_df` égales à 1, 2 et 3. La configuration retenue utilise `min_df=2`.

Les paramètres communs sont :

- `ngram_range=(1,2)` ;
- `lowercase=True` ;
- `strip_accents=None` ;
- `stop_words=None` ;
- `sublinear_tf=True` ;
- `norm="l2"` ;
- `use_idf=True` ;
- `max_df=0.98` ;
- `dtype=float32`.

La représentation description contient 88 959 termes.

## 6.2 TruncatedSVD

TruncatedSVD réduit la représentation TF-IDF à des composantes latentes.

Pour la description :

| Composantes | Variance expliquée cumulée |
|---:|---:|
| 50 | 9,4042 % |
| 100 | 13,6573 % |
| 200 | 19,4049 % |

Ces valeurs décrivent la variance expliquée de la réduction. Elles ne constituent pas des métriques prédictives.

## 6.3 D200

La configuration finale conserve 200 composantes SVD pour la description. Le titre n’est pas utilisé dans l’architecture finale.

# 7. Protocole expérimental et partitions

## 7.1 Partitions

| Partition | Nombre d’annonces |
|---|---:|
| Train | 28 242 |
| Validation | 6 036 |
| Test | 6 048 |

La séparation est réalisée par `host_id`. Les trois partitions ne présentent aucun chevauchement d’identifiant de propriétaire vérifié.

## 7.2 Rôle de chaque partition

- Train : ajustement des préprocesseurs, TF-IDF, SVD et modèles ;
- Validation : comparaison des configurations ;
- Test : évaluation finale sans sélection ultérieure.

## 7.3 Limite d’indépendance physique

Une séparation par `host_id` ne garantit pas qu’une même résidence physique soit représentée dans une seule partition. Le projet ne possède pas de clé vérifiée permettant de résoudre complètement les annonces appartenant au même logement physique.

# 8. Expérimentations et comparaison des modèles

## 8.1 Expérimentations tabulaires — Notebook 07

Les expérimentations tabulaires évaluent notamment :

- Dummy ou régression médiane ;
- Ridge ;
- HistGradientBoosting ;
- Random Forest ;
- ExtraTrees.

Sur la validation associée au Notebook 09 :

| Modèle | MAE | RMSE | R² | Biais |
|---|---:|---:|---:|---:|
| B0 Ridge | 128,7634837 € | 283,9420293 € | 0,4131310 | -3,9722280 € |
| B0 HistGradientBoosting | 111,7742973 € | 263,3526089 € | 0,4951562 | -3,0098677 € |

## 8.2 Expérimentation textuelle — Notebook 08

Le Notebook 08 compare TF-IDF et SVD sur les branches titre, description et combinaison.

| Représentation | Modèle | MAE | RMSE | R² | Biais |
|---|---|---:|---:|---:|---:|
| TF-IDF description | Ridge | 156,9861481 € | 322,4710944 € | 0,2430566 | -12,8433783 € |
| TF-IDF titre | Ridge | 163,9165604 € | 335,8492774 € | 0,1789480 | -13,5273791 € |
| SVD description 200 | Ridge | 158,6537996 € | 333,7205322 € | 0,1893234 | -11,6983026 € |
| SVD description 200 | HGB | 160,1322806 € | 333,4834296 € | 0,1904749 | -11,1446279 € |
| SVD titre + description 200 | Ridge | 153,5153566 € | 329,2733840 € | 0,2107855 | -13,4693815 € |

Ces résultats sont issus de la Validation. Ils ne sont pas les résultats du Test final.

## 8.3 Early Fusion — Notebook 09

Le Notebook 09 teste 10 configurations avec Ridge et HistGradientBoosting, soit 20 configurations.

| Configuration | Détail | MAE | RMSE | R² | Biais |
|---|---|---:|---:|---:|---:|
| B0 Tabulaire | 74 caractéristiques | 111,7742973 € | 263,3526089 € | 0,4951562 | -3,0098677 € |
| T200 HGB | titre, 200 | 113,4259121 € | 268,3532284 € | 0,4758019 | -4,3445243 € |
| D200 Ridge | description, 200 | 127,0319296 € | 280,9299533 € | 0,4255160 | -4,5032200 € |
| D200 HGB | description, 200 | 110,5460576 € | 269,5908664 € | 0,4709556 | -6,2032906 € |
| F200 HGB | titre + description | 111,3876716 € | 268,6719339 € | 0,4745560 | -5,9857882 € |

Dans cette campagne précise de 20 configurations, D200 HGB possède la meilleure MAE.

Cette affirmation ne signifie pas que D200 est meilleur sur toutes les métriques : B0 HGB obtient un meilleur RMSE et R² sur Validation.

## 8.4 MLP — Notebook 10

Le Notebook 10 réalise une campagne distincte de quatre MLP.

| Modèle | Dimensions | MAE | RMSE | R² | Biais |
|---|---:|---:|---:|---:|---:|
| MLP_TABULAR | 74 | 107,5307322 € | 276,2849377 € | 0,4443565 | -36,5323944 € |
| MLP_DESCRIPTION200 | 274 | 111,5221066 € | 273,8723919 € | 0,4540180 | -25,5325447 € |
| MLP_COMBINED100 | 274 | 110,7950785 € | 278,3770448 € | 0,4359097 | -23,9684258 € |
| MLP_COMBINED200 | 474 | 112,8072744 € | 259,5547644 € | 0,5096120 | -25,7157571 € |

MLP_TABULAR présente une MAE Validation inférieure à celle de D200 HGB. MLP_COMBINED200 obtient le meilleur RMSE et R² parmi les MLP disponibles.

Ces résultats ne constituent pas un classement global entre toutes les campagnes : ils proviennent d’une campagne MLP distincte sur la même partition Validation.

# 9. Justification de l’architecture opérationnelle D200 HGB

## 9.1 Architecture retenue

D200 HGB est le modèle opérationnel retenu pour l’application.

La chaîne d’inférence est :

1. construction des 11 variables tabulaires ;
2. imputation et encodage par le préprocesseur ;
3. production de 74 caractéristiques tabulaires ;
4. nettoyage de la description ;
5. transformation TF-IDF ;
6. transformation SVD en 200 composantes ;
7. concaténation 74 + 200 ;
8. matrice finale de 274 caractéristiques ;
9. prédiction par HistGradientBoostingRegressor.

## 9.2 Critères documentés

Les éléments vérifiés dans les sources sont :

- D200 HGB possède la meilleure MAE parmi les 20 configurations du Notebook 09 ;
- il utilise les données tabulaires et textuelles ;
- il conserve une structure Early Fusion ;
- il dispose d’artefacts enregistrés et rechargeables ;
- les prédictions peuvent être reproduites en appelant uniquement `transform` puis `predict`.

## 9.3 Limites de la justification

Il n’est pas démontré que D200 est meilleur que tous les MLP sur toutes les métriques.

Il n’est pas démontré que D200 est le meilleur modèle possible du projet. Les MLP peuvent obtenir des résultats différents sur MAE, RMSE, R² ou biais.

Le choix actuel repose sur les résultats documentés du Notebook 09 et sur l’intégration d’une architecture opérationnelle. Il ne peut pas être présenté comme une preuve universelle de supériorité.

# 10. Évaluation du modèle sur le Test

## 10.1 Protocole

Le Notebook 11 charge D200 HGB déjà entraîné, transforme les données Test et calcule les métriques. Aucun entraînement ni nouvel ajustement n’est effectué.

Le Test contient 6 048 annonces séparées des autres partitions par `host_id`.

## 10.2 Résultats globaux

| Métrique | Résultat |
|---|---:|
| Nombre d’annonces | 6 048 |
| MAE | 115,7193275 € |
| RMSE | 401,8961970 € |
| R² | 0,3138053 |
| Biais | -17,3536681 € |

Le biais négatif indique une sous-estimation moyenne.

## 10.3 Contrôles

Le Notebook 11 vérifie :

- aucun prix réel manquant ;
- aucune prédiction manquante ;
- aucune erreur manquante ;
- aucun ID manquant ;
- aucun ID dupliqué ;
- quatre analyses segmentées dont la somme correspond à 6 048.

# 11. Analyse détaillée des erreurs et des tranches de prix

## 11.1 Erreurs par tranche de prix

| Tranche | Nombre | Prix réel moyen | Prix prédit moyen | MAE | RMSE | Biais |
|---|---:|---:|---:|---:|---:|---:|
| Moins de 100 € | 768 | 73,2407552 € | 120,8821407 € | 50,2234032 € | 72,6612982 € | 47,6413855 € |
| 100–200 € | 2 025 | 149,5789432 € | 196,8591600 € | 55,9259874 € | 73,3223255 € | 47,2802168 € |
| 200–300 € | 1 440 | 243,4349306 € | 276,4914351 € | 65,8208794 € | 91,3095428 € | 33,0565045 € |
| 300–500 € | 1 065 | 379,5844225 € | 378,3938270 € | 107,7089349 € | 141,2589005 € | -1,1905955 € |
| 500–1 000 € | 557 | 686,0689408 € | 528,1552392 € | 244,9400631 € | 302,5014090 € | -157,9137016 € |
| Plus de 1 000 € | 193 | 1 846,4333161 € | 832,6433763 € | 1 047,2802983 € | 2 132,5364273 € | -1 013,7899398 € |

Les annonces très coûteuses sont fortement sous-estimées. Elles dominent le RMSE global.

## 11.2 Erreurs par type de chambre

| Type | Nombre | MAE | RMSE | Biais |
|---|---:|---:|---:|---:|
| Entire home/apt | 5 476 | 120,2054523 € | 420,4121072 € | -21,1851659 € |
| Private room | 553 | 73,0889138 € | 126,9903310 € | 17,8133480 € |
| Shared room | 19 | 63,5403566 € | 70,8480267 € | 63,3790646 € |

## 11.3 Les extrêmes

Le prix maximal du Test est 20 132 €. L’annonce correspondante est :

- ID : `1197728179717957125` ;
- titre : `Par134 - Stunning apartment in St Germain des Prés` ;
- quartier : `Palais-Bourbon` ;
- type : `Entire rental unit` ;
- type de chambre : `Entire home/apt` ;
- prix réel : 20 132 € ;
- prédiction : 2 358,5377 € ;
- erreur : -17 773,4623 €.

Cette annonce illustre fortement la sous-estimation des logements haut de gamme.

# 12. Application Streamlit

## 12.1 Architecture modulaire

L’application contient quatre pages :

1. Accueil et estimation ;
2. Résultat ;
3. Carte de Paris ;
4. À propos.

Les modules principaux sont :

- `src/artifacts.py` ;
- `src/tabular.py` ;
- `src/text.py` ;
- `src/inference.py` ;
- `src/validation.py` ;
- `src/geo.py` ;
- `src/map.py` ;
- `src/ui.py` ;
- `src/formatting.py`.

## 12.2 Chargement des artefacts

L’application charge une seule fois les quatre artefacts nécessaires :

- préprocesseur tabulaire ;
- vectoriseur TF-IDF ;
- SVD ;
- HistGradientBoosting.

Le chargement est effectué en lecture seule. Aucun artefact n’est réajusté pendant une prédiction.

## 12.3 Pipeline d’inférence

1. construction des 11 valeurs tabulaires ;
2. validation des entrées ;
3. recalcul du quartier à partir des coordonnées ;
4. transformation tabulaire en 74 caractéristiques ;
5. nettoyage de la description ;
6. transformation TF-IDF ;
7. transformation SVD en 200 composantes ;
8. concaténation en 274 caractéristiques ;
9. prédiction HGB ;
10. affichage du résultat.

## 12.4 Interface

La page d’estimation présente les informations suivantes :

- localisation et carte ;
- quartier ;
- coordonnées ;
- voyageurs ;
- chambres ;
- lits ;
- salle de bain ;
- type de bien ;
- type de chambre ;
- séjours minimal et maximal ;
- description.

La page résultat affiche le prix estimé, les caractéristiques saisies, les indicateurs de validation et une carte.

## 12.5 Carte géographique

La carte utilise :

- 20 entités GeoJSON ;
- les centroïdes des quartiers ;
- les prix moyens observés ;
- OpenStreetMap comme fond de plan ;
- aucun jeton privé.

## 12.6 Vérifications automatiques

Les tests présents couvrent les artefacts, l’inférence, le texte, les tableaux, la carte, les pages et la validation des entrées. Ces tests vérifient surtout la reproductibilité technique. Ils ne constituent pas une validation scientifique indépendante du Test.

# 13. Difficultés rencontrées

## 13.1 Encodage sémantique interrompu

L’encodage Granite a été interrompu à 8 000 lignes dans un traitement historique. Les fichiers partiels ont été conservés. Ils ne font pas partie de l’architecture finale.

## 13.2 Variables historiques

Plusieurs variables liées à l’hôte sont disponibles dans le brut, mais elles sont exclues du scénario cold-start.

## 13.3 Textes incomplets

Certaines descriptions peuvent être vides ou administratives. La stratégie V2 neutralise certains contenus et conserve les espaces normalisés.

## 13.4 Exclusions de salles de bain

La règle concernant `bathroom_count == 0` et `bathrooms_text` manquant reste insuffisamment justifiée. Elle doit être réexaminée avant toute modification automatique.

## 13.5 Valeurs extrêmes

Les valeurs extrêmes ne sont pas supprimées automatiquement. Elles sont conservées dans les données et analysées par segments.

## 13.6 Indépendance des données

La séparation par propriétaire réduit certains risques de fuite, mais l’indépendance physique du logement n’est pas démontrée.

# 14. Limites méthodologiques et scientifiques

## 14.1 Limites des partitions

- séparation confirmée par `host_id` ;
- aucune clé vérifiée de logement physique ;
- indépendance physique non démontrée ;
- ancien test de 1 327 annonces non utilisé comme test final indépendant.

## 14.2 Limites des comparaisons

Les résultats du Notebook 09, du Notebook 10 et du Notebook 11 correspondent à des campagnes distinctes.

- Notebook 09 : 20 configurations, Validation ;
- Notebook 10 : quatre MLP, Validation ;
- Notebook 11 : D200 HGB, Test.

Ils ne doivent pas être réunis dans un classement global unique.

## 14.3 Limites des mesures

- MAE sensible aux prix moyens et aux segments ;
- RMSE fortement influencé par les extrêmes ;
- R² modéré sur le Test ;
- biais négatif ;
- aucune quantification d’incertitude ;
- aucune généralisation hors Paris.

## 14.4 Limites de l’application

L’application fournit une estimation ponctuelle. Elle ne fournit pas d’intervalle de confiance et ne constitue pas un conseil tarifaire.

# 15. Perspectives d’amélioration

Les perspectives suivantes sont des pistes possibles et n’ont pas toutes été expérimentées :

- identifier une clé de logement physique ;
- améliorer la séparation des logements ;
- auditer les logements très chers ;
- quantifier l’incertitude ;
- évaluer les segments de prix ;
- étudier une calibration des prédictions ;
- comparer d’autres représentations textuelles ;
- confirmer les comportements hors Paris ;
- ajouter une validation indépendante sur nouvelles données ;
- distinguer les annonces saisonnières ;
- renforcer les tests automatisés.

# 16. Conclusion générale

SmartRent a suivi une progression depuis l’audit du brut jusqu’à une application Streamlit. Le projet a étudié les données tabulaires, textuelles, les représentations TF-IDF/SVD, plusieurs modèles classiques, des configurations multimodales et des MLP.

L’architecture opérationnelle retenue est D200 HGB — Early Fusion. Dans les 20 configurations du Notebook 09, elle obtient la meilleure MAE de Validation : 110,5461 €. Cette conclusion est limitée à cette campagne.

Les MLP constituent une campagne distincte. MLP_TABULAR obtient une MAE de 107,5307 € sur la même partition Validation, et MLP_COMBINED200 obtient le meilleur RMSE et R² parmi les MLP disponibles.

Le Test final du Notebook 11 contient 6 048 annonces. Les résultats sont :

- MAE : 115,7193275 € ;
- RMSE : 401,8961970 € ;
- R² : 0,3138053 ;
- biais : -17,3536681 €.

Les annonces à plus de 1 000 € sont fortement sous-estimées. Le modèle reste expérimental et ne doit pas être présenté comme une estimation universelle sans incertitude.

<div class="page-break"></div>

# Annexe A — Glossaire technique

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

Concaténation séparée des caractéristiques tabulaires et textuelles avant le régresseur. Dans SmartRent : 74 caractéristiques tabulaires + 200 composantes SVD = 274 caractéristiques.

## HistGradientBoosting

Modèle d’arbres de décision optimisé par histogrammes et entraîné sur le jeu Train.

## MAE

Moyenne des écarts absolus entre les prix réels et les prix prédits, exprimée en euros par nuitée.

## RMSE

Racine de la moyenne des carrés des erreurs, exprimée en euros par nuitée. Elle pénalise davantage les grandes erreurs que la MAE.

## R²

Proportion de variance observée expliquée par rapport à la moyenne des valeurs réelles.

## Biais

Moyenne de `prix prédit - prix réel`, en euros par nuitée. Une valeur négative indique une sous-estimation moyenne.

## Train

Partition utilisée pour ajuster les préprocesseurs et entraîner les modèles.

## Validation

Partition utilisée pour comparer les configurations sans toucher au Test.

## Test

Partition finale utilisée pour mesurer les performances après sélection du modèle. Elle contient 6 048 annonces séparées des autres partitions par `host_id`. Son indépendance physique exhaustive n’est pas démontrée.

# Annexe B — Traçabilité des sources

| Élément | Source vérifiée |
|---|---|
| Brut 77 149 × 90 | Notebook 01 |
| Candidat 40 347 × 79 | `df_train_candidate_cleaned.parquet` |
| Final 40 326 × 16 | `smartrent_eligible_final.parquet` |
| CSV NLP V2 | `smartrent_eligible_with_description_nlp_v2.csv` |
| Splits | `split_manifest.json` et `split_assignments.parquet` |
| TF-IDF | `artifacts/tfidf_campaign/run_20261210_152607_438156/metadata.json` |
| SVD | `artifacts/svd_campaign/run_20261210_153126/metadata.json` |
| Notebook 09 | `artifacts/multimodal_early_fusion/notebook09/validation_metrics.csv` |
| Notebook 10 | `artifacts/deep_learning/notebook10_mlp_svd/run_20261210_163710/validation_metrics.csv` |
| Notebook 11 | `artifacts/final_evaluation/notebook11/evaluation_hgb_d200_20261210_183339/` |
| Application | `app/`, `src/` et `tests/` |

<div class="page-break"></div>
