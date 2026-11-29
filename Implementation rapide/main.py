import numpy as np
import pandas as pd
from implementationRapide import RandomForest

# 1) Load
train = pd.read_csv("../drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv")
test  = pd.read_csv("../drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv")

# 2) Drop non-numeric columns (SMILES) and separate X,y
X_tr = train.drop(columns=["Label", "SMILES"], errors="ignore")
y_tr = train["Label"].astype(int).to_numpy()

X_te = test.drop(columns=["Label", "SMILES"], errors="ignore")
y_te = test["Label"].astype(int).to_numpy()

# 3) Force everything numeric + fill NaN
X_tr = X_tr.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
X_te = X_te.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)

# 4) Keep column order identical
# Align columns in case
if X_te.shape[1] != X_tr.shape[1]:
    # try to align by column names if possible
    X_tr_df = train.drop(columns=["Label", "SMILES"], errors="ignore")
    X_te_df = test.drop(columns=["Label", "SMILES"], errors="ignore")
    common = [c for c in X_tr_df.columns if c in X_te_df.columns]
    X_tr = X_tr_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    X_te = X_te_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)

# 5) Train with the rapid implementation
rf = RandomForest(n_estimators=25, max_depth=5, seed=42)
rf.fit(X_tr, y_tr)

# 6) Predict & score
pred = rf.predict(X_te)
acc = np.mean(pred == y_te)
n_correct = np.sum(pred == y_te)
n_total = len(y_te)
print("=" * 40)
print("RÉSULTATS - Random Forest (implementationRapide)")
print("=" * 40)
print(f"Jeu d'entraînement : {X_tr.shape[0]} échantillons, {X_tr.shape[1]} caractéristiques")
print(f"Jeu de test        : {X_te.shape[0]} échantillons")
print(f"Nombre d'arbres    : {rf.n_estimators}")
print(f"Profondeur max     : {rf.max_depth}")
print("-" * 40)
print(f"Prédictions correctes : {n_correct} / {n_total}")
print(f"Précision (Accuracy)  : {acc:.4f} ({acc*100:.2f}%)")
print("=" * 40)
