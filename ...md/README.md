# Rapport Explicatif : Implémentation de l'Algorithme Random Forest

---

## 1. Introduction

Le **Random Forest** (forêt aléatoire) est l'un des algorithmes d'apprentissage automatique (machine learning) les plus utilisés, aussi bien pour des tâches de **classification** que de **régression**. Il appartient à la famille des méthodes d'**apprentissage d'ensemble** (ensemble learning), qui combinent plusieurs modèles simples pour obtenir un modèle global plus performant et plus robuste.

Ce rapport a pour but de présenter :
- L'**objectif** de l'algorithme Random Forest,
- Les **principes** sur lesquels il repose,
- Les **étapes détaillées** de son implémentation,
- Un **exemple pratique** de mise en œuvre en Python.

---

## 2. Objectif de l'algorithme

L'objectif principal du Random Forest est de **construire un modèle prédictif précis et stable** en combinant les prédictions de nombreux arbres de décision, plutôt que de s'appuyer sur un seul arbre.

Un arbre de décision unique a tendance à :
- **Sur-apprendre** (overfitting) les données d'entraînement,
- Être très **sensible** aux variations dans les données.

Le Random Forest répond à ces limites en poursuivant trois objectifs concrets :

1. **Réduire la variance** du modèle en moyennant les résultats de plusieurs arbres.
2. **Améliorer la généralisation** (meilleure performance sur des données non vues).
3. **Diminuer le risque de sur-apprentissage** grâce à la diversité introduite entre les arbres.

---

## 3. Principes fondamentaux

Le Random Forest repose sur deux mécanismes clés qui garantissent la diversité entre les arbres :

### 3.1 Le Bagging (Bootstrap Aggregating)

Chaque arbre de la forêt est entraîné sur un **échantillon aléatoire** des données d'entraînement, tiré **avec remise** (bootstrap). Cela signifie que certaines observations peuvent apparaître plusieurs fois dans un même échantillon, tandis que d'autres peuvent être absentes.

### 3.2 La sélection aléatoire de variables (Feature Randomness)

À chaque division (split) d'un nœud dans un arbre, seul un **sous-ensemble aléatoire des variables** (features) est considéré, plutôt que l'ensemble complet. Cela empêche les arbres de toujours privilégier les mêmes variables dominantes et augmente la diversité entre eux.

La combinaison de ces deux sources d'aléatoire est ce qui donne son nom à l'algorithme : une **forêt** d'arbres **aléatoires**.

---

## 4. Étapes d'implémentation détaillées

### Étape 1 — Préparation des données

- Collecte et nettoyage du jeu de données (valeurs manquantes, doublons, valeurs aberrantes).
- Encodage des variables catégorielles si nécessaire.
- Séparation des données en un **jeu d'entraînement** et un **jeu de test** (par exemple 80 % / 20 %).

### Étape 2 — Échantillonnage bootstrap

- Pour chaque arbre à construire (par exemple 100 arbres), un échantillon est tiré **aléatoirement avec remise** à partir du jeu d'entraînement.
- Chaque échantillon a généralement la même taille que le jeu de données original, mais contient des doublons et omet certaines observations (environ 37 % des données ne sont pas sélectionnées ; on les appelle données **out-of-bag**, utiles pour l'évaluation).

### Étape 3 — Construction des arbres de décision

- Un arbre de décision est construit sur chaque échantillon bootstrap.
- À chaque nœud, l'algorithme sélectionne un **sous-ensemble aléatoire de variables** parmi toutes les variables disponibles.
- Le meilleur split parmi ce sous-ensemble est choisi selon un critère de pureté :
  - **Indice de Gini** ou **entropie** pour la classification,
  - **Erreur quadratique moyenne (MSE)** pour la régression.
- Les arbres sont généralement développés **sans élagage** (pruning), jusqu'à une profondeur maximale ou jusqu'à ce que les feuilles soient pures.

### Étape 4 — Répétition du processus

- Les étapes 2 et 3 sont répétées pour créer un grand nombre d'arbres (paramètre `n_estimators`), chacun étant légèrement différent des autres.

### Étape 5 — Agrégation des résultats

- **Classification** : chaque arbre "vote" pour une classe, et la classe majoritaire est retenue (vote majoritaire).
- **Régression** : la prédiction finale correspond à la **moyenne** des prédictions de tous les arbres.

### Étape 6 — Évaluation du modèle

- Le modèle est évalué sur le jeu de test à l'aide de métriques adaptées :
  - Classification : précision (accuracy), rappel, F1-score, matrice de confusion.
  - Régression : MSE, RMSE, R².
- L'erreur **out-of-bag (OOB)** peut aussi être utilisée comme estimation interne de la performance, sans avoir besoin d'un jeu de test séparé.

### Étape 7 — Optimisation des hyperparamètres

Les principaux hyperparamètres à ajuster sont :

| Hyperparamètre | Rôle |
|---|---|
| `n_estimators` | Nombre d'arbres dans la forêt |
| `max_depth` | Profondeur maximale de chaque arbre |
| `max_features` | Nombre de variables considérées à chaque split |
| `min_samples_split` | Nombre minimal d'échantillons requis pour diviser un nœud |
| `min_samples_leaf` | Nombre minimal d'échantillons requis dans une feuille |

L'optimisation se fait généralement par **validation croisée** combinée à une recherche sur grille (`GridSearchCV`) ou une recherche aléatoire (`RandomizedSearchCV`).

---

## 5. Exemple d'implémentation en Python (scikit-learn)

```python
# Importation des bibliothèques nécessaires
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Chargement des données
data = pd.read_csv("donnees.csv")
X = data.drop("cible", axis=1)
y = data["cible"]

# 2. Séparation entraînement / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Création et entraînement du modèle Random Forest
modele = RandomForestClassifier(
    n_estimators=100,      # nombre d'arbres
    max_depth=None,        # profondeur maximale
    max_features="sqrt",   # nombre de variables par split
    random_state=42
)
modele.fit(X_train, y_train)

# 4. Prédiction sur le jeu de test
y_pred = modele.predict(X_test)

# 5. Évaluation du modèle
print("Précision :", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 6. Importance des variables
importances = pd.Series(modele.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False))
```

---

## 6. Avantages et limites

### Avantages
- Très bonne performance générale, sans réglage complexe.
- Robuste au bruit et aux valeurs aberrantes.
- Réduit fortement le risque de sur-apprentissage par rapport à un arbre unique.
- Fournit une mesure de l'**importance des variables**.
- Fonctionne bien avec des données de grande dimension.

### Limites
- Modèle moins **interprétable** qu'un arbre de décision unique ("boîte noire" partielle).
- Peut être **coûteux en calcul** et en mémoire avec un grand nombre d'arbres ou de données volumineuses.
- Moins performant que certaines méthodes de boosting (XGBoost, LightGBM) sur des jeux de données très structurés.

---

## 7. Cas d'usage typiques

- Détection de fraude bancaire.
- Diagnostic médical assisté (classification de maladies).
- Prédiction de désabonnement client (churn).
- Estimation de prix (immobilier, marché financier).
- Analyse de risque de crédit.

---

## 8. Conclusion

Le Random Forest est un algorithme puissant, flexible et relativement simple à mettre en œuvre, qui s'appuie sur la combinaison de nombreux arbres de décision entraînés sur des échantillons et des sous-ensembles de variables aléatoires. Cette approche permet d'obtenir un modèle plus **stable**, plus **précis** et moins sujet au **sur-apprentissage** qu'un arbre de décision isolé.

Son implémentation suit une logique claire — préparation des données, échantillonnage, construction des arbres, agrégation des résultats et évaluation — ce qui en fait un excellent point de départ pour de nombreux projets de machine learning, tout en offrant de solides performances de référence (baseline).
