# -*- coding: utf-8 -*-
"""
main.py — Exécution de l'arbre de décision sur le dataset drug_induced_autoimmunity_prediction
"""

import os
import numpy as np
import pandas as pd
from decision_tree import DecisionTreeClassifier

train_path = "drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv"
test_path = "drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv"

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Fichiers du dataset drug_induced_autoimmunity_prediction introuvables")

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

X_tr = train.drop(columns=["Label", "SMILES"], errors="ignore")
y_tr = train["Label"].astype(int)

X_te = test.drop(columns=["Label", "SMILES"], errors="ignore")
y_te = test["Label"].astype(int)

X_tr = X_tr.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
X_te = X_te.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
y_tr = y_tr.to_numpy(dtype=int)
y_te = y_te.to_numpy(dtype=int)

if X_te.shape[1] != X_tr.shape[1]:
    X_tr_df = train.drop(columns=["Label", "SMILES"], errors="ignore")
    X_te_df = test.drop(columns=["Label", "SMILES"], errors="ignore")
    common = [c for c in X_tr_df.columns if c in X_te_df.columns]
    X_tr = X_tr_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    X_te = X_te_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)

model = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
model.fit(X_tr, y_tr)
preds = model.predict(X_te)
acc = np.mean(preds == y_te)
print(f"Précision (test): {acc:.4f} ({acc*100:.2f}%)")