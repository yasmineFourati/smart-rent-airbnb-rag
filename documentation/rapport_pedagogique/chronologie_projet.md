# Chronologie scientifique du projet SmartRent

## Phase 1 — Audit initial

**Notebook 01**

- audit du snapshot brut ;
- 77 149 lignes × 90 colonnes ;
- aucune modification ;
- identification de la qualité initiale des données.

## Phase 2 — Nettoyage

**Notebook 02**

- nettoyage des données ;
- création de `price_clean`, `name_clean` et `description_clean` ;
- audit des extrêmes ;
- constitution du candidat nettoyé de 40 347 annonces.

## Phase 3 — Analyse exploratoire

**Notebook 03**

- distributions ;
- relations numériques et catégorielles ;
- préparation des décisions de nettoyage.

## Phase 4 — Réconciliation

**Notebook 04**

- vérification des identifiants ;
- comparaison des registres historiques ;
- constitution de la population éligible finale de 40 326 annonces.

## Phase 5 — Prétraitement tabulaire

**Notebook 05**

- imputation ;
- indicateur de salle de bain ;
- One-Hot Encoding ;
- préparation des 11 variables tabulaires finales.

## Phase 6 — Prétraitement textuel

**Notebook 06**

- nettoyage V1 puis V2 ;
- définition TF-IDF ;
- test des embeddings MiniLM et Granite ;
- comparaison TF-IDF ;
- choix du `min_df=2` pour la description ;
- Granite interrompu et conservé comme historique.

## Phase 7 — Baselines tabulaires

**Notebook 07**

- Ridge ;
- HGB ;
- Random Forest ;
- ExtraTrees ;
- expériences de transformation de la cible.

## Phase 8 — Modélisation textuelle

**Notebook 08**

- TF-IDF ;
- SVD 50/100/200 ;
- Ridge ;
- HGB ;
- titre, description et combinaison.

## Phase 9 — Early Fusion

**Notebook 09**

- comparaison tabulaire, texte et fusion ;
- modèle D200 HGB retenu ;
- architecture finale 74 + 200 = 274 caractéristiques.

## Phase 10 — Deep Learning

**Notebook 10**

- MLP tabulaire ;
- MLP description ;
- MLP combinés ;
- HuberLoss ;
- AdamW ;
- arrêt anticipé ;
- résultats uniquement de validation.

## Phase 11 — Test final

**Notebook 11**

- chargement du modèle D200 HGB existant ;
- aucune mise à jour ;
- transformation du Test ;
- prédiction et analyse ;
- MAE 115,72 € ;
- RMSE 401,90 € ;
- R² 0,3138 ;
- biais −17,35 €.

## Phase 12 — Application

Application Streamlit en quatre pages avec inférence locale, carte interactive, validation et tests.
