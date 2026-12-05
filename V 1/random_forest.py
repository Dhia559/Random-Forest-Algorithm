import math
import random
import time

from decision_tree import DecisionTreeClassifier


class RandomForestClassifier:
    def __init__(self, n_trees=25, max_depth=None, min_samples_split=2,
                 max_features=None, random_state=None, verbose=False):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.verbose = verbose
        self.rng = random.Random(random_state)

        # --- État construit par fit / predict ---
        self.trees = []                 # la liste des arbres entraînés
        self.classes_ = None            # classes connues
        self.max_features_ = None       # max_features réellement utilisé
        self.tree_predictions_ = None   # prédictions de chaque arbre (dernier predict)

    def fit(self, X, y):
        """Entraîne n_trees arbres, chacun sur son propre échantillon bootstrap."""
        if len(X) == 0:
            raise ValueError("X est vide : impossible d'entraîner la forêt.")
        if len(X) != len(y):
            raise ValueError(f"X et y n'ont pas la même taille "
                             f"({len(X)} vs {len(y)}).")

        X = [list(row) for row in X]
        y = list(y)
        n = len(X)
        n_features = len(X[0])
        self.classes_ = sorted(set(y), key=str)

        # max_features par défaut : racine carrée du nombre de colonnes
        if self.max_features is None or self.max_features == "sqrt":
            self.max_features_ = max(1, int(math.sqrt(n_features)))
        elif self.max_features == "log2":
            self.max_features_ = max(1, int(math.log2(n_features)))
        else:
            self.max_features_ = self.max_features

        if self.verbose:
            print("=" * 60)
            print("DÉBUT DE L'ENTRAÎNEMENT DE LA FORÊT")
            print(f"  arbres={self.n_trees} | lignes={n} | features={n_features}")
            print(f"  max_features par split={self.max_features_} | "
                  f"max_depth={self.max_depth} | "
                  f"min_samples_split={self.min_samples_split}")
            print("=" * 60)

        self.trees = []
        start_all = time.time()

        for i in range(self.n_trees):
            start = time.time()

            # --- 1. BOOTSTRAP : n indices tirés AVEC remise ---
            indices = [self.rng.randrange(n) for _ in range(n)]
            X_boot = [X[j] for j in indices]
            y_boot = [y[j] for j in indices]
            n_unique = len(set(indices))

            # --- 2. Un arbre avec sa propre graine ---
            seed = None if self.random_state is None else self.random_state + i
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features_,
                random_state=seed,
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

            if self.verbose:
                elapsed = time.time() - start
                print(f"  arbre {i + 1:>3}/{self.n_trees} entraîné | "
                      f"bootstrap: {len(indices)} lignes "
                      f"({n_unique} distinctes, {n - n_unique} jamais vues) | "
                      f"{elapsed:.1f}s")

        if self.verbose:
            print("=" * 60)
            print(f"FIN DE L'ENTRAÎNEMENT : {self.n_trees} arbres en "
                  f"{time.time() - start_all:.1f}s")
            print("=" * 60)

        return self

    def predict(self, X):
        """
        Prédit la classe de chaque ligne de X par vote majoritaire.

        Résultat : liste de classes (même type que celles vues au fit).
        """
        if not self.trees:
            raise RuntimeError("La forêt n'est pas entraînée : appelle fit().")

        X = [list(row) for row in X]

        # --- Chaque arbre prédit TOUTES les lignes ---
        self.tree_predictions_ = []
        for i, tree in enumerate(self.trees):
            self.tree_predictions_.append(tree.predict(X))
            if self.verbose:
                print(f"  [predict] arbre {i + 1:>3}/{len(self.trees)} "
                      f"a prédit {len(X)} lignes")

        # --- Vote majoritaire, ligne par ligne ---
        predictions = []
        for j in range(len(X)):
            votes = {}
            for tree_pred in self.tree_predictions_:
                label = tree_pred[j]
                votes[label] = votes.get(label, 0) + 1
            # égalité : la première classe dans l'ordre de classes_ gagne
            winner = max(self.classes_, key=lambda c: votes.get(c, 0))
            predictions.append(winner)

            if self.verbose and j < 5:
                shown = {str(k): v for k, v in votes.items()}
                print(f"  [vote] ligne {j} : votes={shown} -> {winner}")

        return predictions