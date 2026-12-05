"""Arbre de décision multiway (plusieurs enfants par noeud).

Les variables numériques sont découpées en intervalles une seule fois au
moment du fit. Les variables catégorielles (texte) donnent un enfant par
modalité. L'arbre travaille uniquement avec des index : les données ne sont
jamais recopiées.
"""

import bisect
import math
import numbers
import pickle
import random
from collections import Counter


class Node:
    """Noeud de l'arbre.

    Un noeud interne teste une seule variable et possède plusieurs enfants.
    Une feuille ne possède aucun enfant et porte la classe prédite.
    """

    def __init__(self, prediction=None, feature=None):
        self.prediction = prediction
        self.feature = feature
        self.children = {}

    def is_leaf(self):
        return not self.children


class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2, max_features=None,
                 max_branches=3, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.max_branches = max_branches
        self.random_state = random_state
        self._rng = random.Random(random_state)

        self.root = None
        self.n_features_ = None
        self.is_categorical_ = None
        self.bin_edges_ = None
        self.max_features_ = None

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def fit(self, X, y, sample_indices=None):
        self._check_data(X, y)
        self.n_features_ = len(X[0])
        self.max_features_ = self._resolve_max_features()
        self.is_categorical_ = self._detect_categorical(X)
        self.bin_edges_ = self._make_bin_edges(X)

        indices = list(range(len(X))) if sample_indices is None else sample_indices
        self.root = self._build(X, y, indices, depth=0)
        return self

    def predict(self, X):
        if self.root is None:
            raise RuntimeError("Le modèle n'est pas entraîné : appelez fit().")
        return [self._predict_row(row) for row in X]

    def save(self, path):
        with open(path, "wb") as fichier:
            pickle.dump(self, fichier)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fichier:
            return pickle.load(fichier)

    def __str__(self):
        if self.root is None:
            return "DecisionTree (non entraîné)"
        lignes = []
        self._write(self.root, 0, lignes)
        return "\n".join(lignes)

    # ------------------------------------------------------------------
    # Validation et préparation
    # ------------------------------------------------------------------
    def _check_data(self, X, y):
        if len(X) == 0:
            raise ValueError("X est vide : impossible d'entraîner l'arbre.")
        if len(X) != len(y):
            raise ValueError("X et y n'ont pas le même nombre de lignes.")
        largeur = len(X[0])
        if any(len(row) != largeur for row in X):
            raise ValueError("Toutes les lignes de X doivent avoir la même taille.")

    def _resolve_max_features(self):
        valeur = self.max_features
        if valeur is None:
            return self.n_features_
        if valeur == "sqrt":
            return max(1, int(math.sqrt(self.n_features_)))
        if valeur == "log2":
            return max(1, int(math.log2(self.n_features_)))
        if isinstance(valeur, float) and 0 < valeur <= 1:
            return max(1, int(valeur * self.n_features_))
        return max(1, min(int(valeur), self.n_features_))

    def _detect_categorical(self, X):
        est_categoriel = [False] * self.n_features_
        for row in X:
            for feature, valeur in enumerate(row):
                if not isinstance(valeur, numbers.Real):
                    est_categoriel[feature] = True
        return est_categoriel

    def _make_bin_edges(self, X):
        """Calcule les bornes des intervalles, une seule fois par variable."""
        edges = {}
        for feature in range(self.n_features_):
            if self.is_categorical_[feature]:
                continue
            valeurs = sorted(row[feature] for row in X)
            if len(set(valeurs)) < 2:
                continue
            edges[feature] = self._quantile_edges(valeurs)
        return edges

    def _quantile_edges(self, valeurs):
        k = max(2, self.max_branches)
        edges = []
        for j in range(1, k):
            position = j * len(valeurs) // k
            bas, haut = valeurs[position - 1], valeurs[position]
            if bas < haut:
                edge = (bas + haut) / 2.0
                if not edges or edge != edges[-1]:
                    edges.append(edge)
        return edges

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build(self, X, y, indices, depth):
        comptes = Counter(y[i] for i in indices)
        node = Node(prediction=max(comptes, key=comptes.get))

        if self._should_stop(comptes, indices, depth):
            return node

        split = self._best_split(X, y, indices, comptes)
        if split is None:
            return node

        feature, groupes = split
        node.feature = feature
        for cle, sous_indices in groupes.items():
            node.children[cle] = self._build(X, y, sous_indices, depth + 1)
        return node

    def _should_stop(self, comptes, indices, depth):
        if len(comptes) == 1:
            return True
        if len(indices) < self.min_samples_split:
            return True
        return self.max_depth is not None and depth >= self.max_depth

    def _best_split(self, X, y, indices, comptes_parent):
        gini_parent = self._gini(comptes_parent, len(indices))
        meilleur_gain = 0.0
        meilleur_split = None

        for feature in self._sample_features():
            groupes = self._partition(X, indices, feature)
            if len(groupes) < 2:
                continue
            gain = gini_parent - self._group_gini(groupes, y, len(indices))
            if gain > meilleur_gain:
                meilleur_gain = gain
                meilleur_split = (feature, groupes)

        return meilleur_split

    def _sample_features(self):
        features = range(self.n_features_)
        if self.max_features_ >= self.n_features_:
            return features
        return self._rng.sample(list(features), self.max_features_)

    def _partition(self, X, indices, feature):
        groupes = {}
        if self.is_categorical_[feature]:
            for i in indices:
                groupes.setdefault(X[i][feature], []).append(i)
            return groupes

        edges = self.bin_edges_.get(feature)
        if not edges:
            return groupes
        for i in indices:
            cle = bisect.bisect_right(edges, X[i][feature])
            groupes.setdefault(cle, []).append(i)
        return groupes

    # ------------------------------------------------------------------
    # Impureté
    # ------------------------------------------------------------------
    @staticmethod
    def _gini(comptes, total):
        if total == 0:
            return 0.0
        return 1.0 - sum((compte / total) ** 2 for compte in comptes.values())

    def _group_gini(self, groupes, y, total):
        impurete = 0.0
        for sous_indices in groupes.values():
            comptes = Counter(y[i] for i in sous_indices)
            impurete += (len(sous_indices) / total) * self._gini(
                comptes, len(sous_indices)
            )
        return impurete

    # ------------------------------------------------------------------
    # Prédiction et affichage
    # ------------------------------------------------------------------
    def _predict_row(self, row):
        node = self.root
        while not node.is_leaf():
            cle = self._branch_key(node.feature, row[node.feature])
            enfant = node.children.get(cle)
            if enfant is None:
                break
            node = enfant
        return node.prediction

    def _branch_key(self, feature, valeur):
        if self.is_categorical_[feature]:
            return valeur
        return bisect.bisect_right(self.bin_edges_[feature], valeur)

    def _write(self, node, depth, lignes):
        marge = "  " * depth
        if node.is_leaf():
            lignes.append(f"{marge}-> classe {node.prediction}")
            return
        lignes.append(f"{marge}feature x{node.feature} :")
        for cle, enfant in node.children.items():
            lignes.append(f"{marge}  [{self._branch_label(node.feature, cle)}]")
            self._write(enfant, depth + 2, lignes)

    def _branch_label(self, feature, cle):
        if self.is_categorical_[feature]:
            return f"x{feature} = {cle}"
        edges = self.bin_edges_[feature]
        bas = edges[cle - 1] if cle > 0 else None
        haut = edges[cle] if cle < len(edges) else None
        bas_texte = "-inf" if bas is None else f"{bas:.4g}"
        haut_texte = "+inf" if haut is None else f"{haut:.4g}"
        return f"x{feature} dans ({bas_texte}, {haut_texte}]"
