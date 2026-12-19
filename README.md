# TechNova Partners : comprendre et prédire le départ des salariés

> Projet de formation OpenClassrooms (parcours Data Scientist – Machine Learning).
> Contexte fictif : **TechNova Partners**, ESN spécialisée dans la transformation
> digitale, constate un taux de démission plus élevé que d'habitude.

## La question

Quels facteurs expliquent les départs, et peut-on repérer à l'avance les salariés qui
risquent de partir, pour que les RH agissent ?

## Données

Trois extraits RH sur **1 470 salariés**, dont **16 % ont quitté l'entreprise** :

- SIRH : âge, revenu, poste, département, ancienneté, expérience ;
- évaluations annuelles : performance, satisfaction, heures supplémentaires ;
- sondage annuel : déplacements, formation, distance domicile-travail, épargne salariale.

## Démarche

1. **Analyse exploratoire** et jointure des trois sources ; suppression des colonnes
   constantes.
2. **Feature engineering** : 7 variables métier (score global de satisfaction, fréquence de
   changement d'emploi, revenu relatif à l'expérience…).
3. **Tests d'association** avec la cible (chi² pour les variables catégorielles,
   Kruskal-Wallis pour les numériques) : 8 variables non significatives écartées, puis
   suppression des variables redondantes (corrélation > 0,8).
4. **Modélisation en quatre phases**, en validation croisée stratifiée à 5 plis, avec le
   F1-score comme métrique principale et un seuil de décision ajusté :
   - modèles par défaut contre une référence naïve (`DummyClassifier`) : régression
     logistique, SVC, Random Forest, Gradient Boosting, XGBoost, LightGBM ;
   - rééquilibrage des classes : SMOTE ou pondération des classes ;
   - optimisation des hyperparamètres avec Optuna ;
   - sélection de variables (`SelectFromModel`).
5. **Interprétation** avec SHAP, globale et pour des salariés individuels.

## Résultats

Le modèle retenu est un **SVC linéaire avec SMOTE, optimisé par Optuna** (F1 de 0,64 en
validation croisée). Sur le jeu de test, avec le seuil optimal :

| F1 | Precision | Recall |
|---|---|---|
| 0,50 | 0,61 | 0,43 |

Concrètement, 6 alertes sur 10 correspondent à un vrai départ, et le modèle repère environ
2 départs sur 5.

- Les modèles linéaires battent les ensembles d'arbres, qui surapprennent : il y a peu
  d'exemples positifs (environ 190 à l'entraînement) pour 35 variables.
- Le rééquilibrage seul ne fait que déplacer le seuil ; l'optimisation des hyperparamètres
  est le levier qui améliore vraiment la discrimination.
- **Facteurs de départ principaux** : heures supplémentaires, faible ancienneté, jeune âge,
  déplacements fréquents et longue distance domicile-travail. Ce sont des leviers sur
  lesquels les RH peuvent agir.

## Limites

- Plus de la moitié des départs ne sont pas détectés (recall de 0,43).
- Le jeu est petit (47 départs dans le jeu de test) : les scores varient sensiblement entre
  la validation croisée et le test.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `1_exploration_preprocessing.ipynb` | Analyse exploratoire, feature engineering, tests statistiques, préparation des jeux d'entraînement et de test |
| `2_modelisation.ipynb` | Quatre phases de modélisation, modèle final, interprétation SHAP |
| `preprocessing.py` | Encodage, normalisation et matrice de corrélation |
| `model_training.py` | Entraînement, validation croisée, espaces de recherche Optuna, rééquilibrage |
| `model_plots.py` | Matrices de confusion, courbes ROC et précision-rappel |
| `presentation.pptx` | Support de présentation |

## Reproduire

Les données RH ne sont pas incluses. Placez `extrait_sirh.csv`, `extrait_eval.csv` et
`extrait_sondage.csv` dans `data/`, puis :

```bash
poetry install
poetry run jupyter notebook
```

Exécutez le notebook 1, qui écrit les jeux préparés dans `data/processed_data/`, puis le
notebook 2.

## Stack

Python · pandas · SciPy · scikit-learn · imbalanced-learn · XGBoost · LightGBM · Optuna ·
SHAP · Matplotlib · seaborn
