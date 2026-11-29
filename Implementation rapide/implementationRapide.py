"""
implementationRapide.py - Random Forest from scratch (treelib + numpy)
"""
from collections import Counter
from itertools import count

import numpy as np
import pandas as pd
from treelib import Tree


def gini(y):
    y_arr = np.asarray(y)
    if y_arr.dtype.kind in {'U', 'S', 'O'}:
        _, y_enc = np.unique(y_arr, return_inverse=True)
        p = np.bincount(y_enc) / len(y_enc)
        return 1.0 - np.sum(p ** 2)
    try:
        p = np.bincount(y_arr) / len(y_arr)
        return 1.0 - np.sum(p ** 2)
    except Exception:
        _, y_enc = np.unique(y_arr, return_inverse=True)
        p = np.bincount(y_enc) / len(y_enc)
        return 1.0 - np.sum(p ** 2)


def best_split(X, y, features):
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    best = (None, None, gini(y_arr))
    for f in features:
        col = X_arr[:, f]
        if not np.isfinite(col).any():
            continue
        col_clean = np.where(np.isfinite(col), col, np.nanmedian(col))
        vals = np.unique(col_clean)
        if len(vals) < 2:
            continue
        for t in vals[:-1]:
            mask = col_clean <= t
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            g = (mask.sum() * gini(y_arr[mask]) + (~mask).sum() * gini(y_arr[~mask])) / len(y_arr)
            if g < best[2]:
                best = (f, float(t), g)
    return best[0], best[1]


class DecisionTree:
    def __init__(self, max_depth=5, max_features=None, rng=None):
        self.max_depth = max_depth
        self.max_features = max_features
        self.rng = rng or np.random.default_rng()
        self.tree = Tree()
        self._ids = count()
        self._label_decoder = None

    def fit(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        if y_arr.dtype.kind in {'U', 'S', 'O'}:
            classes, y_arr_enc = np.unique(y_arr, return_inverse=True)
            self._label_decoder = {i: c for i, c in enumerate(classes)}
            y_arr_fit = y_arr_enc.astype(int)
        else:
            classes, y_arr_enc = np.unique(y_arr, return_inverse=True)
            self._label_decoder = None
            y_arr_fit = y_arr_enc.astype(int)

        print("    [TREE] Construction...")
        self._grow(X_arr, y_arr_fit, parent=None, depth=0)
        print(f"    [TREE] OK - {len(self.tree.nodes)} noeuds")
        return self

    def _grow(self, X_arr, y_arr, parent, depth):
        nid = next(self._ids)
        n_samples = len(y_arr)

        X_clean = np.asarray(X_arr, dtype=float)
        for j in range(X_clean.shape[1]):
            col = X_clean[:, j]
            if not np.isfinite(col).all():
                med = np.nanmedian(col)
                if not np.isfinite(med):
                    med = 0.0
                X_clean[:, j] = np.where(np.isfinite(col), col, med)

        y_arr_c = np.asarray(y_arr)
        unique_y = np.unique(y_arr_c)

        if len(unique_y) == 1 or (self.max_depth is not None and depth >= self.max_depth):
            cls = int(np.bincount(y_arr_c).argmax())
            if self._label_decoder is not None:
                label_out = self._label_decoder.get(cls, cls)
            else:
                label_out = cls
            print(f"      [FEUILLE] prof={depth} | n={n_samples} | classe={label_out}")
            if self._label_decoder is not None:
                self.tree.create_node(f"classe {label_out}", nid, parent, data=("leaf", label_out))
            else:
                self.tree.create_node(f"classe {cls}", nid, parent, data=("leaf", cls))
            return

        d = X_clean.shape[1]
        if self.max_features is None or self.max_features >= d or d == 0:
            feats = list(range(d))
        else:
            feats = self.rng.choice(d, self.max_features, replace=False)

        print(f"      [NOEUD] prof={depth} | n={n_samples} | recherche split sur {len(feats)} features...")
        f, t = best_split(X_clean, y_arr_c, feats)
        if f is None or t is None:
            cls = int(np.bincount(y_arr_c).argmax())
            if self._label_decoder is not None:
                label_out = self._label_decoder.get(cls, cls)
            else:
                label_out = cls
            print(f"      [FEUILLE] prof={depth} | n={n_samples} | pas de split -> majorité {label_out}")
            if self._label_decoder is not None:
                self.tree.create_node(f"classe {label_out}", nid, parent, data=("leaf", label_out))
            else:
                self.tree.create_node(f"classe {cls}", nid, parent, data=("leaf", cls))
            return

        print(f"      [SPLIT] prof={depth} | x[{f}] <= {t:.3f}")
        self.tree.create_node(f"x[{f}] <= {t:.2f}", nid, parent, data=("split", f, float(t)))
        mask = X_clean[:, f] <= t
        if mask.sum() == 0 or (~mask).sum() == 0:
            cls = int(np.bincount(y_arr_c).argmax())
            if self._label_decoder is not None:
                label_out = self._label_decoder.get(cls, cls)
            else:
                label_out = cls
            print(f"      [FEUILLE] prof={depth} | n={n_samples} | split invalide -> majorité {label_out}")
            if self._label_decoder is not None:
                self.tree.create_node(f"classe {label_out}", nid, parent, data=("leaf", label_out))
            else:
                self.tree.create_node(f"classe {cls}", nid, parent, data=("leaf", cls))
            return

        print(f"        -> gauche: {mask.sum()} | droite: {(~mask).sum()}")
        self._grow(X_arr[mask], y_arr_c[mask], nid, depth + 1)
        self._grow(X_arr[~mask], y_arr_c[~mask], nid, depth + 1)

    def predict_one(self, x):
        node = self.tree.get_node(self.tree.root)
        x_arr = np.asarray(x)
        while node.data[0] == "split":
            try:
                children = self.tree.children(node.identifier)
                if len(children) != 2:
                    break
                left, right = children[0], children[1]
                feat = node.data[1]
                thresh = node.data[2]
                try:
                    val = float(x_arr[feat])
                except Exception:
                    val = float(x[feat])
                node = left if val <= thresh else right
            except Exception:
                break
        pred = node.data[1]
        if hasattr(self, '_label_decoder') and self._label_decoder is not None and isinstance(pred, (int, np.integer)):
            return self._label_decoder.get(int(pred), pred)
        return pred

    def predict(self, X):
        X_arr = np.asarray(X)
        return np.array([self.predict_one(x) for x in X_arr])


class RandomForest:
    def __init__(self, n_estimators=25, max_depth=5, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.rng = np.random.default_rng(seed)
        self.trees = []

    def fit(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        n_samples = len(X_arr)
        n_features = X_arr.shape[1] if len(X_arr.shape) > 1 else 0
        m = max(1, int(np.sqrt(n_features))) if n_features > 0 else 0

        print(f"[FORET] Bootstrap + {m} features/split | {self.n_estimators} arbres | profondeur max {self.max_depth}")
        self.trees = []
        for i in range(self.n_estimators):
            print(f"\n[ARBRE {i+1}/{self.n_estimators}] Bootstrap...")
            idx = self.rng.integers(0, n_samples, n_samples)
            print(f"  [BOOTSTRAP] {n_samples} échantillons avec remise")
            tree = DecisionTree(self.max_depth, m, self.rng)
            tree.fit(X_arr[idx], y_arr[idx])
            self.trees.append(tree)
        print(f"\n[FORET] {len(self.trees)} arbres construits.")
        return self

    def predict(self, X):
        X_arr = np.asarray(X)
        print(f"[PREDICTION] Vote majoritaire sur {len(self.trees)} arbres...")
        votes = np.array([t.predict(X_arr) for t in self.trees])
        preds = np.array([Counter(c).most_common(1)[0][0] for c in votes.T])
        print("[PREDICTION] Terminé")
        return preds


