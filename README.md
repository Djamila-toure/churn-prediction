# Prédiction du départ de clients (churn)

> Projet personnel, réalisé pour s'exercer. **Les données sont synthétiques** (générées par `src/data.py`, graine fixe) : les chiffres ci-dessous valident la méthode, pas un cas réel.

Classification binaire : prédire si un client télécom va résilier, à partir de son ancienneté, son contrat, sa facture et ses appels au support.

## Méthode
- Pipeline scikit-learn : standardisation des variables numériques, one-hot des catégorielles
- Deux modèles comparés : régression logistique (`class_weight=balanced`) et gradient boosting
- Découpage train/test stratifié (75 / 25), métriques adaptées au déséquilibre : ROC-AUC, PR-AUC, F1

## Résultats (jeu de test, taux de départ 31.4%)
| Modèle | ROC-AUC | PR-AUC | F1 (seuil 0,5) |
|---|---|---|---|
| Régression logistique | 0.7873 | 0.6322 | 0.6195 |
| Gradient boosting | 0.7545 | 0.5907 | 0.4811 |

La régression logistique fait mieux ici : les données synthétiques suivent une relation presque linéaire, et le gradient boosting n'a pas de structure plus complexe à capter. Sur des données réelles, ce classement pourrait être différent.

## Utilisation
```bash
pip install -r requirements.txt
python src/train.py      # entraîne, écrit results/metrics.json, results/confusion_matrix.png, results/model.joblib
pytest
```

## Limites
Données synthétiques, pas de calibration des probabilités ni d'optimisation du seuil selon un coût métier.
