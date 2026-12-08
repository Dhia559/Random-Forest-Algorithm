# -*- coding: utf-8 -*-
# Arbre de décision sur le dataset drug_induced_autoimmunity_prediction.
# L'arbre est sauvegardé après entraînement, puis rechargé et affiché lors
# des exécutions suivantes.

import os

from data import load_dataset
from decision_tree import DecisionTreeClassifier

# Chemin du fichier de sauvegarde du modèle (à côté de ce script).
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "decision_tree.pkl")


def build_model():
    # Crée l'arbre avec les hyperparamètres choisis.
    return DecisionTreeClassifier(
        max_depth=3,
        min_samples_split=2,
        max_branches=2,
        random_state=42,
    )


def load_or_train(X_train, y_train):
    # Si un modèle sauvegardé existe, on le recharge directement.
    if os.path.exists(MODEL_PATH):
        return DecisionTreeClassifier.load(MODEL_PATH)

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
    # 1) Chargement des données.
    X_train, y_train, X_test, y_test = load_dataset()

    # 2) Entraînement (ou rechargement du modèle sauvegardé).
    model = load_or_train(X_train, y_train)

    # 3) Affichage textuel de l'arbre.
    print(model)

    # 4) Prédiction et score.
    predictions = model.predict(X_test)
    score = accuracy(predictions, y_test)
    print(f"Précision (test): {score:.4f} ({score * 100:.2f}%)")


if __name__ == "__main__":
    main()
