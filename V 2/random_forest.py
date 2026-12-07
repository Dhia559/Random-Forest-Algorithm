# Forêt aléatoire : plusieurs arbres multiway entraînés chacun sur un
# échantillon bootstrap, puis vote majoritaire pour prédire.

import pickle
import random
from collections import Counter

from decision_tree import DecisionTreeClassifier


class RandomForestClassifier:
    def __init__(self, n_trees=25, max_depth=None, min_samples_split=2,
                 max_branches=3, random_state=None):
        # --- Paramètres fixés par l'utilisateur ---
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_branches = max_branches
        self.random_state = random_state
        self._rng = random.Random(random_state)  # générateur pour le bootstrap

        # --- Attributs appris pendant fit ---
        self.trees = []        # liste des arbres entraînés
        self.classes_ = None   # classes connues (sert au départage des votes)

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def fit(self, X, y):
        self._check_data(X, y)
        self.classes_ = sorted(set(y), key=str)

        self.trees = []
        for i in range(self.n_trees):
            # 1) Échantillon bootstrap : n indices tirés avec remise.
            indices = self._bootstrap_indices(len(X))

            # 2) Graine différente pour chaque arbre -> diversité.
            graine = None if self.random_state is None else self.random_state + i

            # 3) Entraîne un arbre sur ces lignes (sans recopier X / y).
            arbre = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_branches=self.max_branches,
                random_state=graine,
            )
            arbre.fit(X, y, sample_indices=indices)
            self.trees.append(arbre)
        return self

    def predict(self, X):
        if not self.trees:
            raise RuntimeError("La forêt n'est pas entraînée : appelez fit().")

        # Un compteur de votes par ligne à prédire.
        votes = [Counter() for _ in X]
        for arbre in self.trees:
            for i, prediction in enumerate(arbre.predict(X)):
                votes[i][prediction] += 1

        # Classe la plus votée pour chaque ligne.
        return [self._majority_vote(comptes) for comptes in votes]

    def save(self, path):
        # Sauvegarde la forêt complète (tous les arbres) en pickle.
        with open(path, "wb") as fichier:
            pickle.dump(self, fichier)

    @classmethod
    def load(cls, path):
        # Recharge une forêt sauvegardée.
        with open(path, "rb") as fichier:
            return pickle.load(fichier)

    def __str__(self):
        # Affichage textuel : en-tête puis chaque arbre en entier.
        if not self.trees:
            return "RandomForest (non entraînée)"
        lignes = [f"RandomForest(n_trees={len(self.trees)})"]
        for i, arbre in enumerate(self.trees, start=1):
            lignes.append("")
            lignes.append(f"Arbre {i}:")
            lignes.append(str(arbre))
        return "\n".join(lignes)

    # ------------------------------------------------------------------
    # Préparation / entraînement
    # ------------------------------------------------------------------
    def _check_data(self, X, y):
        if len(X) == 0:
            raise ValueError("X est vide : impossible d'entraîner la forêt.")
        if len(X) != len(y):
            raise ValueError("X et y n'ont pas le même nombre de lignes.")

    def _bootstrap_indices(self, n):
        # Tirage avec remise : certaines lignes reviennent, d'autres jamais.
        return self._rng.choices(range(n), k=n)

    def _majority_vote(self, comptes):
        # Nombre maximal de votes pour cette ligne.
        gagnant = max(comptes.values())
        # Départage déterministe : première classe dans l'ordre classes_.
        for classe in self.classes_:
            if comptes.get(classe, 0) == gagnant:
                return classe
        return next(iter(comptes))
