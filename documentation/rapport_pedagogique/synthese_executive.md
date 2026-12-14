# Synthèse exécutive — SmartRent

## Problème

Estimer le prix affiché par nuitée d’une annonce neuve à Paris sans historique d’hôte.

## Données

- brut : 77 149 annonces × 90 colonnes ;
- final : 40 326 annonces × 16 colonnes tabulaires ;
- splits : 28 242 Train, 6 036 Validation, 6 048 Test.

## Modèle final

**D200 — HistGradientBoosting — Early Fusion**

- 74 caractéristiques tabulaires ;
- 200 composantes SVD issues de la description ;
- 274 caractéristiques finales ;
- cible : `price_clean`;
- titre `name_clean` exclu ;
- images et historique hôte exclus.

## Résultats vérifiés

### Validation

- MAE : 110,5461 € ;
- RMSE : 269,5909 € ;
- R² : 0,4710 ;
- biais : −6,2033 €.

### Test

- MAE : 115,7193 € ;
- RMSE : 401,8962 € ;
- R² : 0,3138 ;
- biais : −17,3537 €.

Le Test est constitué de 6 048 annonces. L’évaluation est réalisée sans réentraînement. L’indépendance physique exhaustive des logements n’est pas démontrée.

## Point fort

D200 HGB présente la meilleure MAE de validation parmi les configurations vérifiées de la comparaison Notebook 09.

## Points faibles

- sous-estimation moyenne ;
- forte dégradation du RMSE sur les logements à plus de 1 000 € ;
- R² Test inférieur à celui de validation ;
- peu d’observations dans certains segments ;
- incertitude non quantifiée.
