
# -*- coding: utf-8 -*-
"""
main.py — Random Forest sur le dataset drug_induced_autoimmunity_prediction
"""

import time
import numpy as np
import pandas as pd
from random_forest import RandomForestClassifier

train_path = "drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv"
test_path = "drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv"

start = time.time()

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

X_train = train.drop(columns=["Label", "SMILES"], errors="ignore")
y_train = train["Label"].astype(int).to_numpy()

X_test = test.drop(columns=["Label", "SMILES"], errors="ignore")
y_test = test["Label"].astype(int).to_numpy()

X_train = X_train.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
X_test = X_test.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()

if X_test.shape[1] != X_train.shape[1]:
    X_tr_df = train.drop(columns=["Label", "SMILES"], errors="ignore")
    X_te_df = test.drop(columns=["Label", "SMILES"], errors="ignore")
    common = [c for c in X_tr_df.columns if c in X_te_df.columns]
    X_train = X_tr_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    X_test = X_te_df[common].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()

model = RandomForestClassifier(
    n_trees=100,
    max_depth=None,
    min_samples_split=2,
    max_features="sqrt",
    random_state=42,
    verbose=False,
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = np.mean(np.array(predictions) == y_test)

print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Execution time: {time.time() - start:.2f} seconds")
