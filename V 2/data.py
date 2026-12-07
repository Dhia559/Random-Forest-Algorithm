# Chargement du dataset, séparé des traitements d'entraînement.

import os

import pandas as pd

# Dossier du dataset (dans le dossier parent de ce script).
DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "drug_induced_autoimmunity_prediction",
)

TRAIN_FILE = "DIA_trainingset_RDKit_descriptors.csv"
TEST_FILE = "DIA_testset_RDKit_descriptors.csv"
IGNORED_COLUMNS = ["Label", "SMILES"]  # Label = cible, SMILES = identifiant texte


def load_dataset():
    # Lecture des deux fichiers CSV.
    train = pd.read_csv(os.path.join(DATA_DIR, TRAIN_FILE))
    test = pd.read_csv(os.path.join(DATA_DIR, TEST_FILE))

    # X = toutes les variables sauf Label et SMILES.
    X_train = train.drop(columns=IGNORED_COLUMNS).to_numpy()
    y_train = train["Label"].to_numpy()

    X_test = test.drop(columns=IGNORED_COLUMNS).to_numpy()
    y_test = test["Label"].to_numpy()

    return X_train, y_train, X_test, y_test
