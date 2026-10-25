# -*- coding: utf-8 -*-
"""
main.py — Arbre de décision sur le dataset drug_induced_autoimmunity_prediction
"""

import os
import time
import numpy as np
import pandas as pd
from decision_tree import DecisionTreeClassifier

# ---------------- Paramètres ----------------
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 2
VERBOSE_TREE = False   # True = affiche chaque split (très long : ~190 features par nœud)
# --------------------------------------------

t0 = time.time()

train_path = "drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv"
test_path = "drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv"

# ============ ÉTAPE 1 : chargement ============
print("=" * 60)
print("ÉTAPE 1 : chargement des données")
print("=" * 60)

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Fichiers du dataset drug_induced_autoimmunity_prediction introuvables")

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
print(f"  train : {train.shape[0]} lignes x {train.shape[1]} colonnes")
print(f"  test  : {test.shape[0]} lignes x {test.shape[1]} colonnes")

X_tr = train.drop(columns=["Label", "SMILES"], errors="ignore")
y_tr = train["Label"].astype(int)

X_te = test.drop(columns=["Label", "SMILES"], errors="ignore")
y_te = test["Label"].astype(int)

# ============ ÉTAPE 2 : préparation ============
print()
print("=" * 60)
print("ÉTAPE 2 : préparation des données")
print("=" * 60)

n_nan_tr = int(X_tr.apply(pd.to_numeric, errors="coerce").isna().sum().sum())
n_nan_te = int(X_te.apply(pd.to_numeric, errors="coerce").isna().sum().sum())
print(f"  valeurs non numériques/manquantes remplacées par 0 : "
      f"train={n_nan_tr}, test={n_nan_te}")

X_tr = X_tr.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
X_te = X_te.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
y_tr = y_tr.to_numpy(dtype=int)
y_te = y_te.to_numpy(dtype=int)

if X_te.shape[1] != X_tr.shape[1]:
    print("  ! nombre de colonnes différent entre train et test -> "
          "on garde seulement les colonnes communes")
    X_tr_df = train.drop(columns=["Label", "SMILES"], errors="ignore")
    X_te_df = test.drop(columns=["Label", "SMILES"], errors="ignore")
    common = [c for c in X_tr_df.columns if c in X_te_df.columns]
    X_tr = X_tr_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    X_te = X_te_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)

print(f"  features utilisées : {X_tr.shape[1]}")
for name, y in (("train", y_tr), ("test", y_te)):
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    print(f"  classes {name} : 0 -> {n0} ({n0 / len(y):.1%}) | "
          f"1 -> {n1} ({n1 / len(y):.1%})")

# ============ ÉTAPE 3 : entraînement ============
print()
print("=" * 60)
print("ÉTAPE 3 : entraînement de l'arbre")
print("=" * 60)
print(f"  max_depth={MAX_DEPTH} | min_samples_split={MIN_SAMPLES_SPLIT}")

model = DecisionTreeClassifier(max_depth=MAX_DEPTH,
                               min_samples_split=MIN_SAMPLES_SPLIT,
                               verbose=VERBOSE_TREE)
t_fit = time.time()
model.fit(X_tr, y_tr)
print(f"  entraînement terminé en {time.time() - t_fit:.1f}s")


# --- Statistiques sur l'arbre construit ---
def tree_stats(node, depth=0):
    """Retourne (nb_noeuds, nb_feuilles, profondeur_max, features_utilisées)."""
    if node.is_leaf():
        return 1, 1, depth, set()
    n_l, f_l, d_l, u_l = tree_stats(node.left, depth + 1)
    n_r, f_r, d_r, u_r = tree_stats(node.right, depth + 1)
    return (1 + n_l + n_r, f_l + f_r, max(d_l, d_r),
            {node.feature} | u_l | u_r)


n_nodes, n_leaves, real_depth, used = tree_stats(model.root)
print(f"  arbre obtenu : {n_nodes} nœuds dont {n_leaves} feuilles")
print(f"  profondeur réelle : {real_depth} (max autorisée : {MAX_DEPTH})")
print(f"  features réellement utilisées : {len(used)} sur {X_tr.shape[1]}")
print(f"  question à la racine : x[{model.root.feature}] < "
      f"{model.root.threshold:.4f} ?")

# ============ ÉTAPE 4 : prédiction ============
print()
print("=" * 60)
print("ÉTAPE 4 : prédiction")
print("=" * 60)

preds_tr = np.array(model.predict(X_tr))
preds = np.array(model.predict(X_te))
print(f"  {len(preds_tr)} lignes de train et {len(preds)} lignes de test prédites")
print("  5 premières lignes de test (vrai -> prédit) :")
for i in range(min(5, len(preds))):
    mark = "OK " if preds[i] == y_te[i] else "ERR"
    print(f"    ligne {i} : {y_te[i]} -> {preds[i]}  {mark}")

# ============ ÉTAPE 5 : résultats ============
print()
print("=" * 60)
print("ÉTAPE 5 : résultats")
print("=" * 60)

acc_tr = np.mean(preds_tr == y_tr)
print(f"  précision sur le TRAIN : {acc_tr:.4f} ({acc_tr * 100:.2f}%)")

correct = int(np.sum(preds == y_te))
print(f"  test : {correct} bonnes prédictions sur {len(y_te)}")

tp_ = int(np.sum((preds == 1) & (y_te == 1)))
tn_ = int(np.sum((preds == 0) & (y_te == 0)))
fp_ = int(np.sum((preds == 1) & (y_te == 0)))
fn_ = int(np.sum((preds == 0) & (y_te == 1)))
print("  matrice de confusion (lignes = vrai, colonnes = prédit) :")
print("                 prédit 0   prédit 1")
print(f"    vrai 0     {tn_:>8}   {fp_:>8}")
print(f"    vrai 1     {fn_:>8}   {tp_:>8}")

acc = np.mean(preds == y_te)
print()
print(f"Précision (test): {acc:.4f} ({acc*100:.2f}%)")
print(f"Temps total : {time.time() - t0:.1f}s")