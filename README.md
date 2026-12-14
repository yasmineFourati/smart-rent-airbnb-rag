# SmartRent — Cold-Start Airbnb Price Prediction with an Integrated RAG Assistant (Paris)

**Estimation du prix affiché par nuitée d'un logement Airbnb à Paris, dans un scénario de nouvel hôte sans historique.**

Projet académique de Data Science et d'Intelligence Artificielle de niveau Master.

---

## 1. Présentation du projet

**SmartRent — Cold-Start** est un projet de Machine Learning consacré à la prédiction du prix affiché par nuitée d'un logement Airbnb situé à Paris intra-muros.

Le problème étudié correspond à un scénario *cold-start* : un nouveau logement est proposé par un hôte ne disposant d'aucun historique d'activité sur la plateforme.

L'objectif est d'étudier dans quelle mesure les caractéristiques du logement, sa localisation et les informations textuelles de son annonce permettent d'estimer son prix à partir des seules informations disponibles au moment de sa mise en ligne.

La nouvelle orientation scientifique repose sur deux modalités :

- **Données tabulaires** : capacité, localisation, caractéristiques du logement et conditions de réservation.
- **Données textuelles** : titre et description de l'annonce.

Les images et les informations historiques des hôtes sont exclues de l'architecture retenue.

> **Important :** les résultats présentés dans ce dépôt correspondent aux expérimentations historiques documentées. Ils ne constituent pas encore la validation définitive de la nouvelle stratégie expérimentale.

---

## 2. Contexte et problématique

La prédiction du prix d'un logement Airbnb dépend de plusieurs facteurs :

- La localisation géographique.
- Le type de logement.
- La capacité d'accueil.
- Le nombre de chambres, de lits et de salles de bain.
- Les conditions de réservation.
- Les informations communiquées dans le titre et la description.

Dans un scénario classique, certaines informations historiques peuvent contribuer à la prédiction : évaluations, avis, ancienneté de l'hôte, statut Superhost ou activité passée.

Cependant, ces informations ne sont pas disponibles pour un nouvel hôte.

SmartRent étudie donc une problématique plus contraignante :

**Comment estimer le prix affiché d'un logement Airbnb lorsque seules ses caractéristiques intrinsèques, sa localisation et son annonce textuelle sont disponibles ?**

---

## 3. Objectifs scientifiques

Le projet poursuit plusieurs objectifs :

1. Construire un pipeline de préparation de données adapté aux annonces Airbnb parisiennes.
2. Identifier les variables pertinentes pour un scénario cold-start.
3. Étudier différentes représentations des informations textuelles.
4. Comparer les modèles tabulaires et textuels.
5. Évaluer différentes stratégies de fusion des modalités.
6. Mettre en place un protocole d'évaluation limitant les fuites de données.
7. Analyser les erreurs de prédiction et les performances selon différents segments.
8. Étudier l'explicabilité et les intervalles de prédiction.
9. Développer une application de démonstration avec Streamlit.

---

## 4. Scénario Cold-Start et périmètre fonctionnel

Le modèle doit utiliser uniquement des informations accessibles pour un nouveau logement sans historique Airbnb.

### Informations utilisées

- Capacité d'accueil.
- Latitude et longitude.
- Quartier.
- Type de propriété.
- Type de chambre.
- Nombre de chambres.
- Nombre de lits.
- Nombre de salles de bain.
- Nombre minimal de nuits.
- Nombre maximal de nuits.
- Titre (`name_clean`) et description (`description_clean`) de l'annonce.

### Informations exclues

- Historique des avis et évaluations.
- Statut Superhost.
- Nombre d'annonces de l'hôte.
- Historique d'activité de l'hôte.
- Informations dépendant de l'activité passée.
- Images et représentations visuelles.

Des références à CLIP et ResNet apparaissent dans des traces historiques, notamment dans le notebook NB02. Elles ne font cependant pas partie du pipeline final D200.

SigLIP n'a pas été identifié dans les artefacts et le code audités. Il est hors périmètre de l'architecture actuellement retenue.

---

## 5. Cible de prédiction

La variable cible est :

`price_clean`

Elle représente le **prix affiché par nuitée, exprimé en euros**.

Le projet ne cherche pas à prédire :

- Le prix total d'un séjour.
- Le revenu réel de l'hôte.
- Le chiffre d'affaires annuel.
- Un prix après réduction.

L'objectif est exclusivement l'estimation du prix affiché par nuitée.

---

## 6. Source et préparation des données

### 6.1. Source

Les données proviennent de [Inside Airbnb](https://insideairbnb.com/get-the-data/), pour les annonces situées à Paris.

Les données brutes ne sont pas incluses dans le dépôt public par défaut.

### 6.2. Volumes identifiés dans la lignée historique

| Étape | Nombre d'annonces |
|---|---:|
| Données brutes historiquement observées | 77 149 |
| Dataset nettoyé candidat | 40 347 |
| Dataset final de modélisation historique | 40 326 |

Le passage de 40 347 à 40 326 correspond à l'exclusion de 21 observations présentant `bathroom_count == 0` et des informations de salle de bain manquantes dans `bathrooms_text`.

Le nombre de 40 326 correspond au jeu final de modélisation de la lignée historique documentée, et non à un dataset définitivement validé pour la nouvelle stratégie.

Un audit global des annonces nettoyées reste prévu afin de réconcilier les différents états des données avant toute nouvelle campagne expérimentale. Le nombre de 42 667 figure dans la synthèse stratégique comme périmètre d'audit décidé, mais il n'a pas été retrouvé comme volume vérifié dans les datasets audités.

### 6.3. Gestion de la qualité des données

Les règles de préparation reposent sur la signification des variables.

Les principes retenus comprennent :

- Exclusion des annonces sans cible exploitable.
- Exclusion des annonces sans titre, description ou coordonnées valides.
- Traitement spécifique des valeurs manquantes selon la variable.
- Conservation des studios valides avec `bedrooms = 0`.
- Audit individuel des valeurs inhabituelles.
- Vérification des doublons et des annonces représentant le même logement.

Les valeurs extrêmes ne doivent pas être supprimées automatiquement sur la seule base de seuils statistiques.

Les règles de qualité devront être réexaminées et documentées dans le cadre de l'audit préalable à la nouvelle stratégie.

---

## 7. Variables tabulaires

Le pipeline historique D200 utilise 11 variables tabulaires.

### Variables numériques

| Variable | Description |
|---|---|
| `accommodates` | Capacité d'accueil |
| `latitude` | Latitude du logement |
| `longitude` | Longitude du logement |
| `bedrooms` | Nombre de chambres |
| `beds` | Nombre de lits |
| `bathroom_count` | Nombre de salles de bain |
| `minimum_nights` | Nombre minimal de nuits |
| `maximum_nights` | Nombre maximal de nuits |

### Variables catégorielles

| Variable | Description |
|---|---|
| `neighbourhood_cleansed` | Quartier |
| `property_type` | Type de propriété |
| `room_type` | Type de chambre |

Le préprocesseur tabulaire du modèle D200 transforme ces variables en **74 caractéristiques**.

Le quartier est déterminé à partir des informations géographiques de l'annonce.

---

## 8. Traitement des données textuelles

Le texte constitue la deuxième modalité du projet.

Les champs textuels de référence sont :

- `name_clean` : titre de l'annonce.
- `description_clean` : description du logement.

### 8.1. Représentation TF-IDF

La méthode TF-IDF permet de représenter les textes sous forme de vecteurs numériques en pondérant les termes selon leur importance dans le corpus.

Elle permet notamment d'étudier :

- Les termes fréquents et discriminants.
- Les expressions utilisées dans les annonces.
- Les caractéristiques du logement communiquées textuellement.

### 8.2. Réduction dimensionnelle SVD

La méthode TruncatedSVD est utilisée pour réduire la dimensionnalité des représentations TF-IDF.

Dans le pipeline historique D200 :

- Texte utilisé : `description_nlp`.
- Vocabulaire TF-IDF : 88 959 caractéristiques.
- Réduction dimensionnelle : 200 composantes.
- Ajustement des transformations sur les données d'entraînement.

### 8.3. Représentations textuelles à comparer

La stratégie scientifique actuelle prévoit trois configurations :

1. TF-IDF, avec SVD si nécessaire.
2. Embeddings sémantiques.
3. Combinaison TF-IDF et embeddings sémantiques.

Le titre et la description devront être étudiés selon un protocole contrôlé.

**Limitation historique :** le modèle D200 utilise uniquement la description. Le titre n'est pas consommé par ce modèle.

---

## 9. Architecture historique du modèle D200

Le candidat historique étudié est `D200__HGB`.

Il repose sur une architecture Early Fusion associant les caractéristiques tabulaires et textuelles.

### Architecture

```mermaid
flowchart TD
    A["Annonce Airbnb"] --> B["Branche tabulaire"]
    A --> C["Branche textuelle"]

    B --> D["Préprocesseur tabulaire"]
    D --> E["74 caractéristiques"]

    C --> F["Description NLP"]
    F --> G["TF-IDF"]
    G --> H["88 959 termes"]
    H --> I["TruncatedSVD"]
    I --> J["200 composantes"]

    E --> K["Early Fusion"]
    J --> K

    K --> L["274 caractéristiques"]
    L --> M["HistGradientBoostingRegressor"]
    M --> N["Prix prédit en €/nuit"]
```

### Caractéristiques du modèle

| Élément | Configuration |
|---|---|
| Architecture | Early Fusion |
| Branche tabulaire | 74 caractéristiques |
| Branche textuelle | 200 composantes SVD |
| Dimension fusionnée | 274 caractéristiques |
| Régresseur | HistGradientBoostingRegressor |
| Identifiant | `D200__HGB` |

Ce modèle constitue un candidat historique documenté. Il ne préjuge pas du modèle final qui sera sélectionné après la nouvelle campagne expérimentale.

---

## 10. Expérimentations historiques réalisées

Les notebooks NB08 à NB11 documentent plusieurs étapes de modélisation et d'évaluation.

| Notebook | Objectif | Statut documenté |
|---|---|---|
| NB08 | Modélisation texte seul | 21 configurations, validation |
| NB09 | Early Fusion tabulaire + texte | 20 configurations, validation |
| NB10 | Expérimentation MLP sur représentations SVD | 4 configurations, validation |
| NB11 | Évaluation historique du candidat D200 | Test historique matérialisé |

### NB08 — Modélisation textuelle

Comparaison de représentations TF-IDF/SVD et de régresseurs, notamment Ridge et HistGradientBoosting.

### NB09 — Early Fusion

Comparaison de configurations tabulaires, textuelles et fusionnées, avec Ridge et HistGradientBoosting.

### NB10 — Deep Learning

Étude de quatre configurations MLP :

- MLP_TABULAR.
- MLP_DESCRIPTION200.
- MLP_COMBINED100.
- MLP_COMBINED200.

### NB11 — Évaluation historique

Évaluation du modèle D200 sur la partition de test historique.

Cette évaluation est documentée dans les artefacts du projet, mais ne constitue pas un nouveau test indépendant.

---

## 11. Protocole expérimental historique

Le protocole documenté repose sur une séparation des données par hôte avec `GroupShuffleSplit`.

### Répartition observée

| Partition | Nombre d'observations |
|---|---:|
| Entraînement | 28 242 |
| Validation | 6 036 |
| Test historique | 6 048 |
| Total | 40 326 |

Les seeds documentées sont 42 et 43.

Les audits rapportent l'absence de chevauchement des identifiants d'annonces et des `host_id` entre les partitions.

### Limites méthodologiques

La séparation par hôte ne démontre pas automatiquement l'indépendance des logements physiques.

En particulier, l'absence d'un identifiant fiable du logement physique ou d'une adresse permettant de confirmer cette indépendance laisse subsister un risque de doublons entre partitions.

La nouvelle stratégie prévoit donc :

- Une séparation stricte par propriétaire.
- Une séparation stricte par logement identifié.
- Un audit des doublons et des groupes de logements.
- La création d'un nouveau test final indépendant.

---

## 12. Métriques d'évaluation

La MAE constitue la métrique principale.

Les métriques complémentaires sont :

- RMSE.
- Coefficient de détermination R².
- Biais moyen.

### Définitions

Pour les valeurs réelles \(y_i\) et les prédictions \(\hat{y}_i\) :

**MAE**

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

**RMSE**

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

**R²**

$$
R^2 = 1-\frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}
$$

**Biais**

$$
Biais = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$$

Un biais négatif indique une tendance à la sous-estimation moyenne.

Les analyses doivent également être réalisées par tranche de prix, type de logement et quartier.

---

## 13. Résultats expérimentaux historiques

Les résultats suivants proviennent des artefacts existants du modèle `D200__HGB`.

### 13.1. Validation — NB09

| Métrique | Résultat |
|---|---:|
| MAE | 110,55 € |
| RMSE | 269,59 € |
| R² | 0,471 |
| Biais | -6,20 € |
| Observations | 6 036 |

### 13.2. Test historique — NB11

| Métrique | Résultat |
|---|---:|
| MAE | 115,72 € |
| RMSE | 401,90 € |
| R² | 0,314 |
| Biais | -17,35 € |
| Observations | 6 048 |

### 13.3. Précautions d'interprétation

Le test NB11 est un test historique dont les prédictions et métriques sont déjà matérialisées.

Il ne doit pas être présenté comme un test final vierge ou indépendant d'un processus de sélection déjà réalisé.

Bien que les artefacts indiquent une séparation par `host_id`, l'indépendance physique des logements entre partitions n'est pas démontrée.

Les résultats doivent donc être interprétés avec prudence.

Ils constituent une référence historique pour les travaux futurs, et non une preuve de performance généralisable à tous les nouveaux logements parisiens.

---

## 14. Architecture de l'application

Le projet contient une application de démonstration développée avec **Streamlit**.

Le point d'entrée est :

`app/Home.py`

L'architecture applicative comprend notamment :

- `app/Home.py` : point d'entrée et navigation entre les cinq pages.
- `app/pages/` : estimation, résultat, carte, assistant conversationnel et présentation du projet.
- `app/assets/` : ressources cartographiques et visuelles nécessaires à l'interface.
- `src/config.py` : configuration du modèle et des artefacts requis.
- `src/artifacts.py` : chargement et contrôle des artefacts en lecture seule.
- `src/tabular.py`, `src/text.py` et `src/inference.py` : préparation des entrées et prédiction.
- `src/chatbot/` : assistant conversationnel local, distinct du modèle de prédiction.
- `tests/` : tests unitaires et d'intégration.

L'application repose sur le candidat expérimental `D200__HGB` décrit plus haut. Elle ne réentraîne pas le modèle : elle transforme l'annonce, puis appelle `predict`.

**Important :** les artefacts du modèle ne sont pas distribués dans le dépôt public. L'application ne peut produire de prédiction que si les quatre fichiers suivants sont fournis localement aux chemins attendus :

```text
artifacts/multimodal_early_fusion/notebook09/models/D200__HGB.joblib
artifacts/multimodal_early_fusion/notebook09/models/hgb_tabular_preprocessor.joblib
artifacts/tfidf_campaign/run_20261210_152607_438156/tfidf_description_vectorizer.joblib
artifacts/svd_campaign/run_20261210_153126/svd_description_200.joblib
```

Le dépôt ne fournit pas de lien de téléchargement pour ces artefacts. Ils doivent être générés ou obtenus à partir des expérimentations autorisées du projet.

Depuis la racine du dépôt, après installation des dépendances et mise en place des artefacts :

```bash
python -m streamlit run app/Home.py
```

Ouvrir ensuite <http://localhost:8501>.

### Assistant conversationnel

Un assistant conversationnel local utilisant Ollama est également présent. Cette fonctionnalité est optionnelle et indépendante de la prédiction.

Pour l'utiliser, installer et démarrer Ollama localement, puis rendre le modèle `llama3.2:1b` disponible. L'assistant peut fournir des réponses partielles si Ollama ou le modèle ne sont pas disponibles ; cela n'ajoute pas d'historique d'hôte à la prédiction.

### RAG documentaire interne : fonctionnement

L'assistant inclut un RAG (*Retrieval-Augmented Generation*) documentaire conçu pour retrouver des passages dans la documentation du projet et les transmettre au modèle de langage comme contexte. Il est distinct du moteur qui sélectionne les annonces comparables et calcule les statistiques de marché : ces calculs restent déterministes et sont effectués en Python.

#### Corpus interrogé

Le corpus est constitué de fichiers versionnés dans le dépôt, sans recherche sur le Web ni source documentaire externe :

- le rapport final SmartRent ;
- les documents pédagogiques : rapport, synthèse exécutive, chronologie, glossaire, inventaire des notebooks et matrice de traçabilité ;
- le tableau `comparaison_experiences.csv` ;
- le guide de l'application `app/README.md` ;
- la page « À propos » de l'application `app/pages/apropos.py`.

Les fichiers sont lus en local, en lecture seule. Les sources et les sections sont conservées pour pouvoir montrer la provenance des passages retrouvés. Si un fichier du corpus n'est pas présent, il n'est pas remplacé par un contenu inventé.

#### Découpage et recherche

Les fichiers Markdown sont d'abord séparés selon leurs titres (`#`, `##`, etc.). Les sections longues sont ensuite découpées en fenêtres d'au plus **1 200 caractères**, avec un chevauchement de **150 caractères**. Les autres fichiers, dont le CSV, sont découpés en fenêtres de même taille. Chaque passage conserve le chemin de son fichier source et, si disponible, le titre de sa section.

À chaque question :

1. Le système construit un vecteur TF-IDF pour chacun des passages et pour la question. La vectorisation utilise les unigrammes et bigrammes, sans tenir compte de la casse et en normalisant les accents.
2. Il calcule la similarité cosinus entre la question et les passages.
3. Il renvoie au plus **quatre passages** ayant un score strictement positif, classés par score. Il n'y a pas de seuil minimal supplémentaire.
4. Les passages et leurs métadonnées — chemin source, section, score et extrait — sont ajoutés au contexte documentaire fourni à l'assistant. L'interface affiche les sources, les sections, les scores et un extrait.

Les passages sont chargés une fois par processus Streamlit et conservés dans le cache mémoire. En revanche, le vecteur TF-IDF et les similarités sont recalculés pour chaque question : le projet ne stocke pas d'index de recherche sur disque.

#### Rôle du RAG et du modèle de langage

Quand une réponse générative est nécessaire, le contexte documentaire récupéré est transmis à Ollama avec les autres faits vérifiés : la prédiction du logement actif, les comparables trouvés par Python, les statistiques calculées et les avertissements. Le modèle `llama3.2:1b`, exécuté localement sur CPU, sert à formuler une réponse en français, en anglais ou en arabe ; il ne remplace ni la recherche des comparables, ni les calculs, ni le modèle de prix.

Certaines réponses — par exemple les listes de comparables ou des réponses numériques déjà calculées — sont rendues directement par du code déterministe plutôt que générées par le LLM. Si Ollama est indisponible ou renvoie une réponse invalide, l'assistant utilise un repli déterministe et peut fournir une réponse partielle.

#### Limites à connaître

- La recherche TF-IDF est lexicale : elle s'appuie sur les mots et expressions présents dans la question et les passages. Ce n'est pas une recherche sémantique par embeddings ; une formulation très différente de celle des documents peut ne pas retrouver le passage pertinent.
- Le RAG porte sur la documentation listée ci-dessus, pas sur l'ensemble des données Airbnb. Les comparables et les statistiques de marché proviennent d'un autre pipeline Python.
- Les quatre meilleurs passages ne garantissent pas une couverture complète de la question. Le modèle peut mal interpréter un extrait ; les réponses doivent être vérifiées en consultant les sources affichées.
- Le corpus peut comporter des informations contradictoires. Le prompt demande de ne pas masquer les contradictions et de privilégier les faits vérifiés, mais cela ne garantit pas leur résolution automatique.
- Si aucun passage pertinent n'obtient de score positif, aucun résultat documentaire n'est renvoyé ; l'assistant doit alors s'abstenir ou répondre seulement à partir des autres faits vérifiés disponibles.
- La génération dépend de la disponibilité locale d'Ollama et du modèle `llama3.2:1b`. Le RAG documentaire et les calculs Python restent séparés de l'entraînement et de l'inférence du modèle de prix.

L'implémentation se trouve dans [`src/chatbot/docs_rag.py`](./src/chatbot/docs_rag.py) ; son intégration à l'assistant dans [`src/chatbot/assistant.py`](./src/chatbot/assistant.py) et [`src/chatbot/prompts.py`](./src/chatbot/prompts.py). Le cache et l'affichage des sources sont gérés par [`app/pages/smartrent_ai_assistant.py`](./app/pages/smartrent_ai_assistant.py).

---

## 15. Installation et environnement

### Prérequis

- Python compatible avec les versions épinglées dans `requirements-app.txt`.
- Git.
- Un environnement virtuel Python (recommandé).

### Windows — PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
python -m streamlit run app\Home.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
python -m streamlit run app/Home.py
```

Ces commandes installent les dépendances applicatives et de test listées dans `requirements-app.txt`. Les dépendances nécessaires pour exécuter les notebooks de recherche peuvent différer. Le démarrage de l'application nécessite aussi les quatre artefacts D200 indiqués dans la section précédente.

---

## 16. Structure du dépôt

Voici les principaux éléments réellement suivis par Git :

```text
.
├── app/
│   ├── Home.py
│   ├── README.md
│   ├── assets/
│   ├── components/
│   └── pages/
├── documentation/
├── notebooks/
├── scripts/
├── src/
│   └── chatbot/
├── tests/
├── .gitignore
├── README.md
└── requirements-app.txt
```

Les données locales (`data/raw`, `data/processed` et `notebooks/data`), les artefacts de modèles (`artifacts`), les environnements virtuels, les caches et certains rapports locaux sont exclus par `.gitignore`. Les notebooks publiés conservent leur code et leur documentation, mais pas les sorties calculées. Il faut donc fournir les données et artefacts localement pour reproduire les expériences ou exécuter l'application.

---

## 17. Tests et validation technique

La suite de tests utilise `pytest`. Depuis la racine du dépôt, avec les dépendances installées et les artefacts locaux requis :

```bash
python -m pytest tests -q
```

Dernière vérification locale : **207 tests réussis** (14 décembre 2026). Un clone public ne contient pas les artefacts et les jeux de données ignorés ; certains tests d'intégration nécessitent donc de les préparer localement avant de pouvoir reproduire ce résultat.

---

## 18. Limites identifiées

Plusieurs limites doivent être prises en compte.

### Limites des données

- Les données représentent un instantané du marché parisien.
- Les annonces peuvent contenir des valeurs manquantes, atypiques ou ambiguës.
- L'indépendance physique des logements entre partitions n'est pas démontrée.

### Limites du modèle historique

- Le candidat D200 utilise uniquement la description, et non le titre.
- Les résultats historiques montrent une dégradation du R² entre validation et test.
- Le biais négatif indique une sous-estimation moyenne.
- Les erreurs peuvent être importantes pour les logements aux prix élevés.

### Limites de l'évaluation

- Le test historique NB11 est déjà consommé.
- La séparation par hôte ne suffit pas à garantir l'indépendance des logements.
- Les résultats doivent être confirmés avec un nouveau protocole de test indépendant.

### Limites de l'application

- Les artefacts du modèle ne sont pas distribués par défaut.
- L'assistant conversationnel dépend d'un service local Ollama.
- La reproductibilité complète dépend de la disponibilité des données et des artefacts nécessaires.

---

## 19. Perspectives de recherche

La nouvelle phase de développement vise à améliorer la rigueur scientifique et les performances du système.

### Représentations textuelles

- TF-IDF.
- Embeddings sémantiques.
- Combinaison TF-IDF et embeddings.

### Architectures

- Early Fusion.
- Late Fusion.

### Modèles

- Ridge et ElasticNet.
- Random Forest et ExtraTrees.
- HistGradientBoosting.
- CatBoost, XGBoost et LightGBM.
- MLP.

### Évaluation

- Baselines.
- Comparaison cible directe et log1p.
- Optimisation des hyperparamètres.
- Validation groupée.
- Nouveau test final indépendant.
- Analyse par tranche de prix, type de logement et quartier.

### Fonctionnalités avancées

- Conformal Prediction pour les intervalles de prédiction.
- SHAP pour l'explicabilité.
- Analyse des contributions des caractéristiques textuelles.

Ces éléments constituent des objectifs de recherche. Ils ne doivent pas être interprétés comme des fonctionnalités déjà implémentées ou validées.

---

## 20. Technologies

Technologies identifiées dans le projet :

- Python.
- pandas.
- NumPy.
- scikit-learn.
- TF-IDF.
- TruncatedSVD.
- HistGradientBoostingRegressor.
- Streamlit.
- Folium.
- pytest.
- Ollama (assistant conversationnel local).

D'autres bibliothèques pourront être utilisées dans les expérimentations futures selon les représentations et modèles retenus.

---

## 21. Sources et références

- [Inside Airbnb](https://insideairbnb.com/get-the-data/) — source des données d'annonces.
- [Scikit-learn](https://scikit-learn.org/stable/) — outils de préparation et de Machine Learning.
- [Streamlit](https://docs.streamlit.io/) — développement de l'application.
- [Folium](https://python-visualization.github.io/folium/) — cartographie interactive.
- [Ollama](https://ollama.com/) — exécution locale de modèles de langage.

---

## 22. Licence et utilisation des données

À ce jour, aucun fichier `LICENSE` n'est inclus dans le dépôt. La publication sur GitHub ne constitue donc pas une licence accordant des droits de réutilisation, de modification ou de redistribution du code ; contacter l'auteur pour toute demande de ce type.

Les données Inside Airbnb, les données dérivées, les identifiants, les partitions et les artefacts de modèles ne sont pas redistribués dans ce dépôt.

Toute redistribution des données Inside Airbnb ou de données dérivées devra respecter les conditions de la source et faire l'objet d'une vérification préalable.

Les fichiers contenant des informations identifiantes, des données sensibles ou des éléments non destinés à la diffusion publique doivent être exclus du dépôt.

---

## 23. Statut du projet

**SmartRent — Cold-Start est un projet académique en évolution.**

Le pipeline D200 constitue une réalisation expérimentale historique documentée.

La nouvelle phase scientifique vise à auditer les données et les anciens travaux, puis à construire et évaluer rigoureusement une architecture tabulaire + texte adaptée au scénario cold-start.

Les décisions méthodologiques, les expériences, les résultats et les limites seront documentés progressivement afin de garantir la traçabilité et la reproductibilité du projet.

---

*Projet académique de Data Science et Intelligence Artificielle — SmartRent.*
