# -*- coding: utf-8 -*-
# Random Forest sur le dataset drug_induced_autoimmunity_prediction.
# Le modèle est sauvegardé après entraînement puis rechargé directement
# lors des exécutions suivantes.

import os
import time

from data import load_dataset
from random_forest import RandomForestClassifier

# Chemin du fichier de sauvegarde du modèle (à côté de ce script).
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "random_forest.pkl")


def build_model():
    # Crée la forêt avec les hyperparamètres choisis.
    return RandomForestClassifier(
        n_trees=100,
        max_depth=None,
        min_samples_split=2,
        max_branches=2,
        random_state=42,
    )


def load_or_train(X_train, y_train):
    # Si un modèle sauvegardé existe, on le recharge directement.
    if os.path.exists(MODEL_PATH):
        return RandomForestClassifier.load(MODEL_PATH)

    # Sinon on entraîne, on sauvegarde, puis on renvoie le modèle.
    model = build_model()
    model.fit(X_train, y_train)
    model.save(MODEL_PATH)
    return model


def accuracy(predictions, y_test):
    # Proportion de prédictions correctes.
    return sum(prediction == target
               for prediction, target in zip(predictions, y_test)) / len(y_test)


def main():
    start = time.time()

    # 1) Chargement des données.
    X_train, y_train, X_test, y_test = load_dataset()

    # 2) Entraînement (ou rechargement du modèle sauvegardé).
    model = load_or_train(X_train, y_train)

    # 3) Affichage textuel de la forêt (chaque arbre en entier).
    print(model)

    # 4) Prédiction sur le jeu de test.
    predictions = model.predict(X_test)

    # 5) Résultats.
    print(f"Test accuracy: {accuracy(predictions, y_test) * 100:.2f}%")
    print(f"Execution time: {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
