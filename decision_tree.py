import random
class Node:
    feature = None      #index de la colonne testée """
    threshold	=None   #"""le nombre """
    left	=None       #"""l'enfant où la réponse est """
    right = None 	    #"""l'enfant où la réponse est non"""
    prediction= None    #"""rien (None)"""
    proba = None 
    def __init__(self): 
        pass
    def is_leaf(self):
        return(self.left ==None and self.right == None )


class DecisionTreeClassifier:

    def __init__(self, max_depth=None, min_samples_split=2,
                 max_features=None, random_state=None, verbose=False):
        # --- Configuration ---
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = random.Random(random_state)
        self.verbose = verbose

        # --- État construit par fit ---
        self.root = None            # le nœud racine = tout l'arbre
        self.classes_ = None        # liste ordonnée des classes (texte)
        self.encoding = None        # dict classe -> nombre (encodage)
        self.n_features_ = None     # nombre de colonnes vu au fit

    # ================================================================
    #  OUTIL D'AFFICHAGE
    # ================================================================

    def _log(self, depth, message):
        """Affiche un message indenté selon la profondeur (si verbose)."""
        if self.verbose:
            print("    " * depth + message)

    def _name(self, label):
        """Convertit un label encodé (0, 1, ...) en nom de classe lisible."""
        if self.classes_ is not None and isinstance(label, int) \
                and 0 <= label < len(self.classes_):
            return str(self.classes_[label])
        return str(label)

    # ================================================================
    #  CONSTRUCTION DE L'ARBRE
    # ================================================================

    def _build_tree(self, X, y, depth, side="racine"):

        # --- Créer le nœud (vide pour l'instant) ---
        node = Node()

        # --- PHASE PRÉPARATOIRE : réponse par défaut si on devient feuille.
        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        majoritaire = max(counts, key=counts.get)   # classe la plus fréquente
        total = len(y)
        if total:
            proba = {k: v / total for k, v in counts.items()}
        else:
            proba = {}

        # --- AFFICHAGE : état du nœud courant ---
        counts_txt = {self._name(k): v for k, v in counts.items()}
        self._log(depth, f"[{side}] profondeur={depth} | {total} lignes | "
                         f"classes={counts_txt} | gini={self._gini(y):.4f}")

        # ============ ARRÊTS (dans l'ORDRE, avant tout split) ============

        # Arrêt 1 : nœud pur (une seule classe) -> rien à apprendre
        if len(counts) == 1:
            node.prediction = majoritaire
            node.proba = proba
            self._log(depth, f"  -> FEUILLE (arrêt 1 : nœud pur) "
                             f"=> {self._name(majoritaire)}")
            return node

        # Arrêt 2 : trop peu de lignes pour oser couper
        if len(X) < self.min_samples_split:
            node.prediction = majoritaire
            node.proba = proba
            self._log(depth, f"  -> FEUILLE (arrêt 2 : {len(X)} lignes < "
                             f"min_samples_split={self.min_samples_split}) "
                             f"=> {self._name(majoritaire)}")
            return node

        # Arrêt 3 : profondeur maximale atteinte
        if self.max_depth is not None and depth >= self.max_depth:
            node.prediction = majoritaire
            node.proba = proba
            self._log(depth, f"  -> FEUILLE (arrêt 3 : profondeur max "
                             f"{self.max_depth} atteinte) "
                             f"=> {self._name(majoritaire)}")
            return node

        # --- Chercher LA question à poser sur CE nœud ---
        self._log(depth, "  ... recherche du meilleur split")
        split = self._best_split(X, y)

        # Arrêt 4 : aucun split n'améliore (gain <= 0) -> feuille
        if split is None:
            node.prediction = majoritaire
            node.proba = proba
            self._log(depth, f"  -> FEUILLE (arrêt 4 : aucun split avec gain "
                             f"> 0) => {self._name(majoritaire)}")
            return node

        # ============ SINON : nœud interne ============

        feature, threshold, gain = split

        # Couper X et y avec le MÊME masque (ils restent alignés)
        left_X, left_y, right_X, right_y = [], [], [], []
        for j, row in enumerate(X):
            if row[feature] < threshold:
                left_X.append(row)
                left_y.append(y[j])
            else:
                right_X.append(row)
                right_y.append(y[j])

        # Garde-fou : on préfère une feuille à une récursion infinie.
        if not left_X or not right_X:
            node.prediction = majoritaire
            node.proba = proba
            self._log(depth, f"  -> FEUILLE (garde-fou : enfant vide) "
                             f"=> {self._name(majoritaire)}")
            return node

        self._log(depth, f"  -> QUESTION : x[{feature}] < {threshold:.4f} ? "
                         f"(gain={gain:.4f}) | oui={len(left_X)} lignes, "
                         f"non={len(right_X)} lignes")

        # --- RÉCURSION : les enfants s'appellent eux-mêmes, avec moins de
        #     lignes. C'est ce qui fait "grandir" tout l'arbre. ---
        node.feature = feature
        node.threshold = threshold
        node.left = self._build_tree(left_X, left_y, depth + 1, side="oui")
        node.right = self._build_tree(right_X, right_y, depth + 1, side="non")
        return node


    def fit(self, X, y):
        # --- 1. Vérifications ---
        if len(X) == 0:
            raise ValueError("X est vide : impossible d'entraîner l'arbre.")
        if len(X) != len(y):
            raise ValueError(f"X et y n'ont pas la même taille "
                             f"({len(X)} vs {len(y)}).")

        X = [list(row) for row in X]
        y = list(y)
        self.n_features_ = len(X[0])

        # --- 2. Encodage des classes ---
        self.classes_ = sorted(set(y), key=str)
        self.encoding = {c: i for i, c in enumerate(self.classes_)}
        y_enc = [self.encoding[label] for label in y]

        if self.verbose:
            print("=" * 60)
            print("DÉBUT DE L'ENTRAÎNEMENT (fit)")
            print(f"  lignes={len(X)} | features={self.n_features_} | "
                  f"classes={self.classes_}")
            print(f"  encodage={self.encoding}")
            print(f"  max_depth={self.max_depth} | "
                  f"min_samples_split={self.min_samples_split} | "
                  f"max_features={self.max_features}")
            print("=" * 60)

        # --- 3. Construction de l'arbre ---
        self.root = self._build_tree(X, y_enc, depth=0)

        if self.verbose:
            print("=" * 60)
            print("FIN DE L'ENTRAÎNEMENT")
            print("=" * 60)

        return self

    def _predict_row(self, row, trace=False):
        """
        Fait descendre UNE ligne dans l'arbre jusqu'à une feuille.
        Retourne le nœud-feuille atteint.
        """
        node = self.root
        step = 0
        while not node.is_leaf():
            go_left = row[node.feature] < node.threshold
            if trace:
                answer = "oui -> gauche" if go_left else "non -> droite"
                print(f"    étape {step}: x[{node.feature}]="
                      f"{row[node.feature]} < {node.threshold:.4f} ? "
                      f"{answer}")
            node = node.left if go_left else node.right
            step += 1
        return node

    def predict(self, X):
        """
        Prédit la classe de chaque ligne de X.

        Résultat : liste de classes en texte (ex. "No"/"Yes").
        """
        if self.root is None:
            raise RuntimeError("Le modèle n'est pas entraîné : appelle fit().")

        predictions = []
        for i, row in enumerate(X):
            if self.verbose:
                print(f"[predict] ligne {i} : {list(row)}")
            leaf = self._predict_row(row, trace=self.verbose)
            result = self.classes_[leaf.prediction]   # décodage nombre -> texte
            if self.verbose:
                print(f"    => FEUILLE atteinte : prédiction = {result}")
            predictions.append(result)
        return predictions

    # ================================================================
    #  BRIQUES DE CALCUL (privées)
    # ================================================================

    def _gini(self, labels):
        """
        Impureté de Gini d'un tas de classes (numériques).

        1 - somme(p_k^2) pour chaque classe k présente.
        0 = pur ; maximum (~0.5 pour 2 classes) = mélange équitable.
        """
        total = len(labels)
        if total == 0:
            return 0.0
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        somme = 0.0
        for count in counts.values():
            p = count / total
            somme += p * p
        return 1.0 - somme

    def _weighted_gini(self, left, right):
        """
        Pureté moyenne d'un split : moyenne pondérée par la taille
        des impuretés des deux enfants.
        """
        total = len(left) + len(right)
        share_left = len(left) / total
        share_right = len(right) / total
        return share_left * self._gini(left) + share_right * self._gini(right)

    def _best_split(self, X, y):

        parent_gini = self._gini(y)

        best_gain = 0.0       # le meilleur gain vu jusqu'ici
        best = None           # le meilleur couple (feature, seuil, gain)

        # --- Quelles colonnes considérer ? ---
        features = list(range(len(X[0])))
        if self.max_features is not None and self.max_features < len(features):
            features = self.rng.sample(features, self.max_features)
            if self.verbose:
                print(f"      features tirées au hasard : {features}")

        # ============ BOUCLE 1 : sur chaque feature ============
        for f in features:
            values = sorted(set(row[f] for row in X))

            # Une seule valeur -> aucune coupe possible -> on saute
            if len(values) < 2:
                continue

            feature_best_gain = 0.0
            feature_best_thr = None

            # ============ BOUCLE 2 : sur chaque seuil candidat ============
            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2.0

                left_y, right_y = [], []
                for j, row in enumerate(X):
                    if row[f] < threshold:
                        left_y.append(y[j])
                    else:
                        right_y.append(y[j])

                wgini = self._weighted_gini(left_y, right_y)
                gain = parent_gini - wgini   # amélioration = avant - après

                if gain > feature_best_gain:
                    feature_best_gain = gain
                    feature_best_thr = threshold

                if gain > best_gain:
                    best_gain = gain
                    best = (f, threshold, gain)

            if self.verbose:
                if feature_best_thr is None:
                    print(f"      feature {f} : aucun seuil utile")
                else:
                    print(f"      feature {f} : meilleur seuil="
                          f"{feature_best_thr:.4f} (gain={feature_best_gain:.4f})")

        # None si aucune question n'a amélioré (arrêt 4 dans _build_tree)
        return best