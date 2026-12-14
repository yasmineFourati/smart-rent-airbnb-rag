# SmartRent Cold-Start — Application d'estimation et assistant RAG documentaire (Paris)

Application **Streamlit** en 5 pages qui estime le prix d'une nuitée pour une
annonce Airbnb **neuve** à Paris, en contexte **cold-start** : aucune variable
d'historique d'hôte (ancienneté, avis, Superhost, occupation) n'est utilisée.

> **Statut : expérimental.** Les métriques affichées proviennent du jeu de
> **validation** (6 036 annonces). L'évaluation finale sur le jeu de **test**
> (6 048 annonces) n'a **pas** été réalisée. Les valeurs sont des estimations
> indicatives, **sans intervalle de confiance**, et ne constituent pas un
> conseil tarifaire.

---

## 1. Lancement

Depuis la racine du dépôt (nécessaire pour que les chemins de configuration
soient résolus correctement) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python -m streamlit run app\Home.py
```

Sous macOS/Linux, active l'environnement avec `source .venv/bin/activate` et
lance `python -m streamlit run app/Home.py`. Puis ouvrir
<http://localhost:8501>.

### Artefacts nécessaires

Les quatre artefacts D200 sont exclus du dépôt. L'application doit les trouver
aux chemins définis dans `src/config.py` avant de pouvoir produire une
estimation. Les données Airbnb et les artefacts ne sont pas téléchargés
automatiquement.

---

## 2. Les 5 pages

| # | Page | Fichier | Rôle |
|---|------|---------|------|
| 1 | Accueil & Estimation | `app/Home.py` + `app/pages/estimation.py` | Formulaire en 4 blocs : localisation (carte cliquable + quartier + coordonnées), capacité et caractéristiques, conditions de réservation, description. |
| 2 | Résultat | `app/pages/resultat.py` | Prix en €/nuitée (2 décimales, format français), résumé de l'annonce, indicateurs, carte, mention expérimentale. |
| 3 | Carte de Paris | `app/pages/carte.py` | 20 quartiers : frontières officielles, centroïdes réels, prix moyens observés, choropleth, clic → mise à jour du formulaire. |
| 4 | **SmartRent AI Assistant** | `app/pages/smartrent_ai_assistant.py` | Assistant conversationnel : explication + analyse marché + comparables + stats + doc ; contexte `sr_prediction` ; FR/EN/AR. |
| 5 | À propos | `app/pages/apropos.py` | Problématique cold-start, méthode Early Fusion, tableau comparatif des configurations, fiche du modèle, limites scientifiques, provenance des ressources. |

`app/Home.py` est le **seul point d'entrée** : il déclare les 5 pages avec
`st.navigation` / `st.Page`, le thème, le lien latéral et le pied de page.
C'est aussi le seul endroit où `st.set_page_config` est appelé.

---

## 3. Architecture

```
app/
├── Home.py                  # point d'entrée / routeur (st.navigation)
├── pages/
│   ├── estimation.py        # page 1 — formulaire
│   ├── resultat.py          # page 2 — résultat
│   ├── carte.py             # page 3 — carte interactive
│   ├── smartrent_ai_assistant.py  # page 4 — SmartRent AI Assistant
│   └── apropos.py           # page 5 — à propos
├── components/theme.css     # thème Airbnb (rouge #FF385C, surfaces blanches)
└── assets/
    ├── airbnb_logo.svg      # logo officiel (Wikimedia Commons)
    ├── airbnb_logo.png
    ├── paris_arrondissements.geojson   # frontières Open Data Paris (202223 o)
    └── quartier_centroids.csv          # centroïdes + prix moyens réels

src/                         # logique métier, sans Streamlit sauf ui.py
├── config.py                # constantes, chemins, bornes, mentions scientifiques
├── artifacts.py             # chargement des 4 artefacts (@st.cache_resource)
├── text.py                  # clean_text + nlp_clean_v2 (Notebooks 02 & 05)
├── tabular.py               # construction de la ligne tabulaire (11 colonnes)
├── inference.py             # matrice 274 colonnes + prédiction
├── validation.py            # contrôle de saisie (coordonnées, plages, catégories)
├── geo.py                   # centroïdes, quartier le plus proche, GeoJSON
├── map.py                   # construction des cartes Folium
├── formatting.py            # format français (prix, nombres, fiche modèle)
├── ui.py                    # en-tête, pied de page, thème, état de session
└── chatbot/                 # SmartRent AI Assistant (context/retrieval/stats/RAG/LLM/orchestration)

tests/                       # tests app + chatbot
scripts/build_app_assets.py  # régénère quartier_centroids.csv
```

### Chaîne d'inférence (reproduction stricte du Notebook 09)

```
11 champs tabulaires ──► hgb_tabular_preprocessor.joblib ──► 74 colonnes (float64)
description brute ──► clean_text ──► nlp_clean_v2 ──► TF-IDF (88 959 termes)
                                    ──► TruncatedSVD(200) ──► 200 colonnes (float32)
concaténation ──► assert 274 colonnes ──► HistGradientBoostingRegressor ──► prix
```

**Règles strictes respectées :**

- **Aucun `fit()`** à l'exécution : uniquement `transform` puis `predict`.
- **Aucun réentraînement**, aucune modification de dataset, de notebook ou
  d'artefact existant.
- Le tabulaire reste en **float64** (jamais converti en float32) : c'est la
  condition de la reproduction exacte des prédictions de l'artefact.
- **Pas de champ titre** : le modèle D200 ne consomme que la description.
- Le jeu de **test final n'est jamais utilisé** pour régler l'interface.

---

## 4. Résultats de validation (Notebook 09)

Jeu de validation : **6 036** annonces (entraînement : 28 242 ; test : 6 048).

| Configuration | MAE (€) | RMSE (€) | R² | Biais (€) |
|---|---|---|---|---|
| **D200__HGB (retenu)** | **110,55** | 269,59 | 0,471 | −6,20 |
| B0_TABULAR HGB (sans texte) | 111,77 | 263,35 | 0,495 | −3,01 |
| F200 HGB (texte + titre) | 111,39 | 268,67 | 0,475 | −5,99 |
| D200 Ridge | 127,03 | 280,93 | 0,426 | −4,50 |

Le modèle retenu a la **meilleure MAE** des 20 configurations testées, mais un
**R² légèrement inférieur** au modèle tabulaire seul : l'apport du texte est
réel mais modeste. Voir `app/pages/apropos.py` et `src/config.py`.

---

## 5. Tests

```bat
python -m pytest tests -q
```

**207 tests réussis** lors du dernier lancement local (14 décembre 2026).
Cette vérification a été effectuée dans l'environnement de développement avec
les artefacts et données locaux disponibles ; un clone propre ne les contient
pas.

| Fichier | Couvre |
|---|---|
| `test_artifacts.py` | existence, chargement, dimensions 74/88 959/200/274, `fit()` jamais appelé, intégrité des fichiers, catégories connues |
| `test_text.py` | `clean_text` et `nlp_clean_v2` ; **0 différence sur les 40 326 descriptions** du jeu de données |
| `test_tabular.py` | ordre exact des 11 colonnes, dtypes, valeurs manquantes, catégorie inconnue ignorée → 74 colonnes |
| `test_inference.py` | 274 colonnes, float64 conservé, entrée de test **264,4043431317544 = artefact exact**, 30 lignes de validation reproduites à l'identique, robustesse (description vide, salle de bain manquante, HTML/URL), déterminisme, aucun réentraînement |
| `test_validation.py` | coordonnées hors Paris rejetées, plages numériques, séjour min > max, catégorie inconnue avertit sans bloquer |
| `test_map.py` | 20 centroïdes réels (somme = 40 326 annonces), GeoJSON officiel 20 entités, cartes Folium construites, **aucun jeton/clé privé** dans le rendu |
| `test_pages.py` | les 5 pages + le routeur s'exécutent sans exception, aucun champ titre, contenu attendu affiché |

---

## 6. Provenance des ressources

| Ressource | Source | Usage |
|---|---|---|
| **Logo** | Logo officiel Airbnb « Bélo », **Wikimedia Commons** : <https://commons.wikimedia.org/wiki/File:Airbnb_Logo_B%C3%A9lo.svg> — fichiers `app/assets/airbnb_logo.svg` (3 485 o) et `airbnb_logo.png` (13 539 o) | En-tête de l'application. Aucun logo fabriqué. |
| **Frontières des arrondissements** | **Open Data Paris**, jeu « arrondissements » (API officielle, domaine `opendata.paris.fr`) — fichier GeoJSON embarqué `app/assets/paris_arrondissements.geojson` (202 223 o, 20 entités, champ `l_aroff`) | Contours des 20 quartiers sur la carte. Chargement **hors ligne**, aucune requête réseau à l'exécution. |
| **Centroïdes et prix moyens** | Calculés sur les 40 326 annonces du jeu de données par `scripts/build_app_assets.py` → `app/assets/quartier_centroids.csv` | Marqueurs, sélection de quartier, statistiques affichées. |
| **Fond de plan** | **OpenStreetMap** (tuiles `OpenStreetMap`) | Cartes Folium. **Aucune clé privée, aucun jeton.** |
| **Modèle et artefacts** | Notebook 09 du projet, `artifacts/multimodal_early_fusion/notebook09/` et `artifacts/tfidf_campaign/`, `artifacts/svd_campaign/` | Inférence en lecture seule. |
| **Données** | Annonces Airbnb publiques de Paris (jeu du projet, 40 326 lignes) | Lecture seule pendant les tests (partition validation uniquement). |

Aucune donnée saisie dans le formulaire n'est transmise à un serveur externe :
l'inférence est effectuée **localement**.

---

## 7. Notes techniques

- **Windows / 16 Go de RAM** : les artefacts sont chargés une seule fois grâce
  à `@st.cache_resource` ; le premier appel prend quelques secondes, les
  suivants sont immédiats.
- **`st.set_page_config`** n'est appelé que dans `app/Home.py` (règle
  Streamlit : une seule fois par exécution).
- Les chemins des pages sont relatifs au point d'entrée (`app/`), conformément
  à l'API `st.navigation` / `st.Page` de Streamlit 1.68.
- Régénérer les centroïdes après changement de dataset :
  `python scripts/build_app_assets.py`

---

## 8. SmartRent AI Assistant

### Présentation
Page indépendante **SmartRent AI Assistant** :

> Assistant conversationnel d'explication et d'analyse du marché locatif Airbnb parisien.

- N'ajoute aucune modification au modèle `D200__HGB`, aux artefacts, aux
  notebooks, aux datasets ni au pipeline d'inférence. Ne relance jamais
  `predict_nightly_price`. Ne recalcule ni ne remplace le prix prédit.
- Consomme **`sr_prediction`** produit par `app/pages/estimation.py`, sans
  ressaisie : prix prédit, 11 caractéristiques + description, localisation +
  quartier + renseignements disponibles.
- Sans prédiction : invite à d'abord faire une estimation sur la page principale.
- **Conversation session-only** (`sr_chat_history`, `sr_chat_active_prediction`,
  `sr_chat_listing_signature`, `sr_chat_pending_new_prediction`, …) ; aucune
  mémoire persistante. Questions de suivi sans répéter le contexte.
- **Changement de logement** : nouvelle prédiction détectée par signature ;
  si conversation existante → confirmation. Confirmation : efface l'historique
  + démarre avec le nouveau logement. Refus : contexte + conversation
  **anciens** conservés. Jamais de mélange. Réinitialisation conversation sans
  toucher `sr_prediction`.
- **Français / anglais / arabe.**

### Architecture (modules `src/chatbot/`)
| Fichier | Rôle |
|---|---|
| `context.py` | snapshot `sr_prediction` ; `ListingInput` ; signature ; session ; no-mixing ; confirmation/reset |
| `retrieval.py` | recherche comparables hybride (filtres + Haversine + classement + limites + traçabilité) |
| `stats.py` | médiane Q1 Q3 IQR min max ; proximité ; n ; fiabilité Faible/Moyenne/Élevée ; avertissements |
| `docs_rag.py` | RAG documentaire **sources internes** (`documentation/`, `app/README`, `app/pages/apropos`), chunks + TF-IDF cosinus + provenance, cache mémoire, **aucun embedding**, aucune source externe |
| `llm.py` | client Ollama local CPU `num_gpu=0`, `llama3.2:1b`, `stream=false`, timeout + retry borné + erreurs + `model_available`, aucun auto-download, aucune clé |
| `prompts.py` | system prompt verified-facts + no-invention + no-SHAP + prix triple + NB09/NB11 + langues + fallback déterministe FR/EN/AR |
| `assistant.py` | orchestration : contexte + comparables + stats + reliability + warnings + doc + LLM + fallback + réponses déterministes vérifiées pour numérique + explication prix |

**Interface** `app/pages/smartrent_ai_assistant.py` : `st.chat_input`,
`st.chat_message`, spinner, cartes conversationnelles (prix, titre si
disponible, quartier, distance, type, chambre, capacité, chambres, lits, salle
de bain avec manquant≠zéro), tableau comparatif, KPI Q1–Q3, fiabilité,
avertissements, provenance RAG, reset ; style existant. Page enregistrée dans
`app/Home.py`. Dataset + doc caches `@st.cache_resource`. `name_clean` n'est
pas fabriqué.

### Moteur des comparables (paramètres implémentés + statut validation)
- **Source** `notebooks/data/processed/smartrent_eligible_with_description_nlp_v2.csv`
  (40 326, read-only). **Pas** `smartrent_eligible_final.parquet` (modèle).
- Filtres **hard** : Paris intra-muros ; coords valides ; `price_clean`
  exploitable ; **`room_type` strictement identique**. **Jamais relâché.**
- **Même quartier `neighbourhood_cleansed` prioritaire.** Si `n_returned < n_min`
  pour `room_type`, expansion progressive. **Haversine.**
  `250 m → 500 m → 1 km → 1,5 km → 2 km`, **r_max=2 km.**
- Distingue `same_quartier` / `quartiers_voisins` + `source_geo`.
- **Classement** (pas `price_clean`, pas `minimum_nights`, pas `maximum_nights`) :
  `s_geo`, `s_accommodates`, `s_property`, `s_bedrooms`, `s_beds`,
  `s_bathroom`, `s_quartier`, `s_text`. `s_text` titre + description ;
  `description_nlp` si non vide sinon `description_clean` sinon pas de score
  texte ; `name_clean` si transmis (**app SmartRent actuelle ne le transmet
  pas**) ; titre + description query. `bathroom_count` absent **≠ zéro** ;
  `bedrooms=0` studio valide ; `beds` checks ; `bathroom_count=0` distinct ;
  `minimum/maximum` exclus. **Propositions de poids documentées, à valider**
  (geo .30 / text .20 / accommodates .15 / property .10 / bedrooms .10 /
  beds .05 / bathroom .05 / quartier .05), composantes indisponibles exclues +
  renormalisées.
- **Résultats** `n_min=5`, `n_max=10`, si 5–9 tous, si <5 disponibles après
  r_max tous + avertissement, **ne pas relâcher**, **max 2 par `host_id`.**
- **Aucune détection supplémentaire de doublons physiques.** Doublons
  `name_clean`, `description`, `lat/lon`, `name+lat/lon`, `name+lat/lon+price`
  connus (audit) ; pas de clé logement physique.
- `id` unique. Prix `price_clean` = prix affiché observé, **pas** prix
  réservé. Prix prédit SmartRent **pas** prix réservé / prix réel.

### Statistiques + proximité + fiabilité
- `n`, médiane, Q1, Q3, IQR, min, max ; plage **Q1–Q3** + médiane, **pas**
  intervalle de prédiction. **Uniquement les comparables sélectionnés.**
- **Price compare** explicitement défini : `inférieur` si prix prédit < Q1 ;
  `proche` si Q1 ≤ prix prédit ≤ Q3 ; `supérieur` si prix prédit > Q3.
  Seuils proposés pour validation ; pas causalité.
- `Faible/Moyenne/Élevée` : 3 dimensions (n, géo, similarité structurelle +
  textuelle), formule + `QUALITY_THRESHOLDS`, **proposée documentée, pas
  validée**, pas confiance D200.
- Avertissements : n insuffisant, expansion, quartiers voisins, manquants,
  `name_clean`, `description_nlp`/`description_clean` fallback, `n_pool`,
  `n_dropped_per_host`, `n_dropped_n_max`, `n_hosts`, concentration hôtes,
  diversité limitée, doublons potentiels, `bathroom_count`, `r_used`,
  `filters_never_relaxed`, avertissements prédiction ; **informations
  insuffisantes + partiel + ce qui manque.**

### Fiabilité LLM + verified facts + abstention + no invention
- Llama **formulate only**. Calculs + sources vérifiés Python.
- Réponses **déterministes vérifiées** pour stats numériques claires + explication
  prix FR/EN/AR + abstention insufficient.
- Pas `SHAP`, pas causalité ; pas prix garanti ; pas intervalle confiance ;
  pas `host_about` / reviews / Superhost / occupation / images / historique ;
  pas titre `name_clean` inventé ; pas `price_clean` dans score.
- **NB09** = validation ; **NB11** = test historique ; test historique **1327**
  non confondu ; test final indépendant en attente ; modèle expérimental +
  estimation indicative ; pas conseil tarifaire.
- `price_clean`, `name_clean`, `description_clean`, `description_nlp`, quartiers,
  types, `host_id`, metrics NB09/NB11 verified + documented contradictions
  restent sources ; pas `host_about`.

### LLM `llama3.2:1b` + Ollama CPU (sans dépendance ajoutée)
- Paquet `ollama` **non requis** ; `requests` ; `OLLAMA_BASE_URL`
  `http://localhost:11434`, `OLLAMA_MODEL=llama3.2:1b`, `num_gpu=0`,
  `num_gpu` **forcé** ; CPU ; pas GPU MX350 ; pas Qwen3-Embedding ; pas autre
  LLM.
- Timeout `OLLAMA_TIMEOUT_SECONDS=60`, `OLLAMA_RETRIES=1`, temperature `0.2`,
  `num_ctx=4096`, `num_predict=700`, `keep_alive`. Retry borné uniquement
  erreurs transitoires ; pas retry inutile modèle absent.
- **Ollama indisponible / modèle absent / timeout / JSON invalide / réponse
  vide / erreur HTTP** → réponse partielle déterministe + comparables/stats
  vérifiés + avertissements + indisponibilité + `error_reason`, sans message
  technique brut utilisateur. **SmartRent prédiction reste opérationnelle.**
- **Multilingue techniquement vérifié** (appels FR/EN/AR), qualité `llama3.2:1b`
  **mixte** : English strong, French/AR limited ; hallucination résiduelle sur
  prose libre Llama possible ; mitigations déterministes pour stats + explication
  prix + verified rendering + strict prompt + abstention ; qualité pas prouvée
  partout.
- CPU i5-1155G7 + 16 Go ; premier appel lent ; génération observée ~10–30 s
  sur CPU ; pas benchmark claim global.

### Lancer + tester le chatbot
1. Vérifier Ollama sans rien installer ni télécharger :
   ```bat
   ollama list
   ```
   `llama3.2:1b` doit être listé. Ne pas lancer `ollama pull` sans autorisation
   si le modèle est absent. Ollama local service doit tourner.
2. Lancer l'application :
   ```bat
   python -m streamlit run app\Home.py
   ```
3. Page principale : effectuer une estimation → page **SmartRent AI Assistant**.
4. Poser par exemple :
   - « Pourquoi mon logement est-il estimé à ce prix ? »
   - « Quels logements sont similaires au mien ? »
   - « Quel est le prix médian des studios dans mon quartier ? » *(sous réserve
     des filtres réels : `room_type`, quartier, etc.)*
   - « Mon prix estimé est-il supérieur à celui des logements comparables ? »
   - « Comment interpréter mon estimation ? » / « Quelles sont les limites ? »
   - Same in English / Arabic.
5. Nouvelle prédiction pendant conversation → choisir confirmer / conserver.
   Reset possible. **App SmartRent reste testable même si Ollama est arrêté.**
   ```bat
   python -m pytest tests -q
   ```
   Sous-ensemble : `tests/test_chatbot_*`.
