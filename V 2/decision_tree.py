# Arbre de décision multiway (plusieurs enfants par noeud).
# - variables numériques : découpées en intervalles calculés une seule fois au fit ;
# - variables catégorielles (texte) : un enfant par modalité ;
# - l'arbre ne recopie jamais les données : il travaille avec des indices de lignes.

import bisect
import numbers
import pickle
import random
from collections import Counter


class Node:
    """Noeud de l'arbre.

    - prediction : classe majoritaire du noeud (utilisée si c'est une feuille) ;
    - feature    : indice de la variable testée (None pour une feuille) ;
    - children   : dictionnaire {clé de branche -> Node enfant}.
    """

    def __init__(self, prediction=None, feature=None):
        self.prediction = prediction
        self.feature = feature
        self.children = {}

    def is_leaf(self):
        # Une feuille n'a aucun enfant.
        return not self.children


class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2,
                 max_branches=3, random_state=None):
        # --- Paramètres fixés par l'utilisateur ---
        self.max_depth = max_depth                  # profondeur max (None = illimitée)
        self.min_samples_split = min_samples_split  # nb min de lignes pour tenter un split
        self.max_branches = max_branches            # nb max d'intervalles pour le numérique
        self._rng = random.Random(random_state)     # générateur aléatoire (graine = random_state)

        # --- Attributs appris pendant fit (suffixe _) ---
        self.root = None              # racine de l'arbre
        self.n_features_ = None       # nombre de variables (colonnes)
        self.is_categorical_ = None   # liste de booléens : variable catégorielle ou non
        self.bin_edges_ = None        # {variable -> liste triée de bornes d'intervalles}
        self.max_features_ = None     # nb de variables tirées à chaque split

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def fit(self, X, y, sample_indices=None):
        self.n_features_ = len(X[0])  # nombre de colonnes

        # Nombre de variables testées par split, fixé à floor(log2(n)).
        self.max_features_ = max(1, self.n_features_.bit_length() - 1)

        # Repère les colonnes catégorielles et calcule les bornes du numérique.
        self.is_categorical_ = self._detect_categorical(X)
        self.bin_edges_ = self._make_bin_edges(X)

        # Lignes utilisées : toutes pour un arbre seul, ou l'échantillon bootstrap de la forêt.
        indices = list(range(len(X))) if sample_indices is None else sample_indices

        # Construction récursive de l'arbre à partir de ces lignes.
        self.root = self._build(X, y, indices, depth=0)
        return self

    def predict(self, X):
        # Impossible de prédire sans arbre entraîné.
        if self.root is None:
            raise RuntimeError("Le modèle n'est pas entraîné : appelez fit().")
        # Une prédiction par ligne.
        return [self._predict_row(row) for row in X]

    def save(self, path):
        # Sauvegarde l'objet complet (arbre inclus) dans un fichier pickle.
        with open(path, "wb") as fichier:
            pickle.dump(self, fichier)

    @classmethod
    def load(cls, path):
        # Recharge un modèle sauvegardé précédemment.
        with open(path, "rb") as fichier:
            return pickle.load(fichier)

    def __str__(self):
        # Affichage textuel de l'arbre (déclenché par print(model)).
        return self.to_text()

    # ------------------------------------------------------------------
    # Préparation des données
    # ------------------------------------------------------------------
    def _detect_categorical(self, X):
        # Si une valeur d'une colonne n'est pas un nombre, la colonne est catégorielle.
        est_categoriel = [False] * self.n_features_
        for row in X:
            for feature, valeur in enumerate(row):
                if not isinstance(valeur, numbers.Real):
                    est_categoriel[feature] = True
        return est_categoriel

    def _make_bin_edges(self, X):
        # Calcule les bornes des intervalles, une seule fois par variable numérique.
        edges = {}
        for feature in range(self.n_features_):
            if self.is_categorical_[feature]:
                continue  # les catégorielles n'ont pas d'intervalles

            valeurs = sorted(row[feature] for row in X)  # tri unique de la colonne
            if len(set(valeurs)) < 2:
                continue  # variable constante : aucun split possible

            edges[feature] = self._quantile_edges(valeurs)
        return edges

    def _quantile_edges(self, valeurs):
        # Coupe en max_branches tranches d'effectifs proches et renvoie les
        # milieux entre deux valeurs voisines (bornes des intervalles).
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
    # Construction de l'arbre
    # ------------------------------------------------------------------
    def _build(self, X, y, indices, depth):
        # Compte les classes parmi les lignes de ce noeud.
        comptes = Counter(y[i] for i in indices)

        # Classe majoritaire = prédiction par défaut du noeud.
        node = Node(prediction=max(comptes, key=comptes.get))

        # Conditions d'arrêt -> le noeud reste une feuille.
        if self._should_stop(comptes, indices, depth):
            return node

        # Cherche le meilleur split ; si aucun, le noeud reste une feuille.
        split = self._best_split(X, y, indices, comptes)
        if split is None:
            return node

        # Crée un enfant par groupe (intervalle ou modalité).
        feature, groupes = split
        node.feature = feature
        for cle, sous_indices in groupes.items(): #  cle = numéro d'intervalle (numérique) 0 1 2 3 .... ou modalité (catégoriel) a b c ....  ;
            node.children[cle] = self._build(X, y, sous_indices, depth + 1)
        return node

    def _should_stop(self, comptes, indices, depth):
        # Noeud pur : une seule classe.
        if len(comptes) == 1:
            return True
        # Pas assez de lignes pour continuer.
        if len(indices) < self.min_samples_split:
            return True
        # Profondeur maximale atteinte.
        return self.max_depth is not None and depth >= self.max_depth

    def _best_split(self, X, y, indices, comptes_parent):
        # Impureté du noeud avant le split.
        gini_parent = self._gini(comptes_parent, len(indices))
        meilleur_gain = 0.0
        meilleur_split = None

        # On ne teste que les variables tirées au hasard.
        for feature in self._sample_features():
            # Découpe les lignes en groupes selon cette variable.
            groupes = self._partition(X, indices, feature)
            if len(groupes) < 2:
                continue  # un seul groupe -> aucun split possible

            # Gain = baisse d'impureté apportée par ce split.
            gain = gini_parent - self._group_gini(groupes, y, len(indices))
            if gain > meilleur_gain:
                meilleur_gain = gain
                meilleur_split = (feature, groupes)

        return meilleur_split

    def _sample_features(self):
        # Toutes les variables si le tirage couvre tout, sinon sous-ensemble aléatoire.
        features = range(self.n_features_)
        if self.max_features_ >= self.n_features_:
            return features
        return self._rng.sample(list(features), self.max_features_)

    def _partition(self, X, indices, feature):
        # Construit {clé de branche -> liste d'indices de lignes}.
        groupes = {}

        if self.is_categorical_[feature]:
            # Catégoriel : une clé par modalité.
            for i in indices:
                groupes.setdefault(X[i][feature], []).append(i)
            return groupes

        # Numérique : une clé par intervalle (via les bornes précalculées).
        edges = self.bin_edges_.get(feature)
        if not edges:
            return groupes
        for i in indices:
            cle = bisect.bisect_right(edges, X[i][feature])
            groupes.setdefault(cle, []).append(i)
        return groupes

    # Impureté (indice de Gini)

    @staticmethod
    def _gini(comptes, total):
        # Gini = 1 - somme(p_i^2), p_i = proportion de chaque classe.
        if total == 0:
            return 0.0
        return 1.0 - sum((compte / total) ** 2 for compte in comptes.values())

    def _group_gini(self, groupes, y, total):
        # Moyenne pondérée des Gini des groupes (poids = taille du groupe).
        impurete = 0.0
        for sous_indices in groupes.values():
            comptes = Counter(y[i] for i in sous_indices)
            impurete += (len(sous_indices) / total) * self._gini(
                comptes, len(sous_indices)
            )
        return impurete

    # Prédiction

    def _predict_row(self, row):
        # Descend jusqu'à une feuille en suivant les clés de branche.
        node = self.root
        while not node.is_leaf():
            cle = self._branch_key(node.feature, row[node.feature])
            enfant = node.children.get(cle)
            if enfant is None:
                break  # valeur inconnue : on s'arrête sur le noeud courant
            node = enfant
        return node.prediction

    def _branch_key(self, feature, valeur):
        # Même règle qu'à l'entraînement pour retrouver la branche.
        if self.is_categorical_[feature]:
            return valeur  # modalité brute
        return bisect.bisect_right(self.bin_edges_[feature], valeur)  # numéro d'intervalle

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    # Affichage textuel
    def to_text(self):
        # Point d'entrée de l'affichage : la racine puis ses branches.
        if self.root is None:
            return "DecisionTree (non entraîné)"
        lignes = [self._node_text(self.root)]
        self._write(self.root, "", lignes)
        return "\n".join(lignes)

    def _write(self, node, prefix, lignes):
        # Pas de descente dans une feuille ni dans un sous-arbre "pur".
        if node.is_leaf() or self._pure_class(node) is not None:
            return

        cat = self.is_categorical_[node.feature]
        # Branches triées : indices de bins croissants, ou modalités par ordre alphabétique.
        enfants = sorted(node.children.items(),
                         key=lambda kv: str(kv[0]) if cat else kv[0])

        for i, (cle, enfant) in enumerate(enfants):
            dernier = i == len(enfants) - 1
            connecteur = "└── " if dernier else "├── "
            suite = "    " if dernier else "│   "
            condition = self._branch_label(node.feature, cle)
            lignes.append(f"{prefix}{connecteur}{condition}  →  {self._node_text(enfant)}")
            self._write(enfant, prefix + suite, lignes)

    def _node_text(self, node):
        classe = self._pure_class(node)
        if classe is not None:
            return f"■ classe {classe}"
        return f"? x{node.feature}"

    def _pure_class(self, node):
        # Classe unique si toutes les feuilles du sous-arbre sont identiques, sinon None.
        if node.is_leaf():
            return node.prediction
        classes = {self._pure_class(c) for c in node.children.values()}
        return classes.pop() if len(classes) == 1 and None not in classes else None

    def _branch_label(self, feature, cle):
        if self.is_categorical_[feature]:
            return f"x{feature} = {cle}"
        edges = self.bin_edges_[feature]
        bas = edges[cle - 1] if cle > 0 else None
        haut = edges[cle] if cle < len(edges) else None
        if bas is None:
            return f"x{feature} ≤ {haut:.4g}"
        if haut is None:
            return f"x{feature} > {bas:.4g}"
        return f"{bas:.4g} < x{feature} ≤ {haut:.4g}"