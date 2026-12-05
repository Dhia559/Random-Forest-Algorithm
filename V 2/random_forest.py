"""Forêt aléatoire : plusieurs arbres multiway entraînés sur des
échantillons bootstrap, puis vote majoritaire.
"""

import math
import pickle
import random
from collections import Counter

from decision_tree import DecisionTreeClassifier


class RandomForestClassifier:
    def __init__(self, n_trees=25, max_depth=None, min_samples_split=2,
                 max_features="sqrt", max_branches=3, random_state=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.max_branches = max_branches
        self.random_state = random_state
        self._rng = random.Random(random_state)

        self.trees = []
        self.classes_ = None
        self.max_features_ = None

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def fit(self, X, y):
        self._check_data(X, y)
        self.classes_ = sorted(set(y), key=str)
        self.max_features_ = self._resolve_max_features(len(X[0]))

        self.trees = []
        for i in range(self.n_trees):
            indices = self._bootstrap_indices(len(X))
            graine = None if self.random_state is None else self.random_state + i
            arbre = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features_,
                max_branches=self.max_branches,
                random_state=graine,
            )
            arbre.fit(X, y, sample_indices=indices)
            self.trees.append(arbre)
        return self

    def predict(self, X):
        if not self.trees:
            raise RuntimeError("La forêt n'est pas entraînée : appelez fit().")

        votes = [Counter() for _ in X]
        for arbre in self.trees:
            for i, prediction in enumerate(arbre.predict(X)):
                votes[i][prediction] += 1
        return [self._majority_vote(comptes) for comptes in votes]

    def save(self, path):
        with open(path, "wb") as fichier:
            pickle.dump(self, fichier)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fichier:
            return pickle.load(fichier)

    def __str__(self):
        return f"RandomForest(n_trees={len(self.trees)})"

    # ------------------------------------------------------------------
    # Préparation
    # ------------------------------------------------------------------
    def _check_data(self, X, y):
        if len(X) == 0:
            raise ValueError("X est vide : impossible d'entraîner la forêt.")
        if len(X) != len(y):
            raise ValueError("X et y n'ont pas le même nombre de lignes.")

    def _resolve_max_features(self, n_features):
        valeur = self.max_features
        if valeur is None:
            return n_features
        if valeur == "sqrt":
            return max(1, int(math.sqrt(n_features)))
        if valeur == "log2":
            return max(1, int(math.log2(n_features)))
        if isinstance(valeur, float) and 0 < valeur <= 1:
            return max(1, int(valeur * n_features))
        return max(1, min(int(valeur), n_features))

    def _bootstrap_indices(self, n):
        """Tirage aléatoire avec remise, sans recopier les données."""
        return self._rng.choices(range(n), k=n)

    def _majority_vote(self, comptes):
        gagnant = max(comptes.values())
        for classe in self.classes_:
            if comptes.get(classe, 0) == gagnant:
                return classe
        return next(iter(comptes))
