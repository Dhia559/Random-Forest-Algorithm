# -*- coding: utf-8 -*-
"""Arbre de décision sur le dataset drug_induced_autoimmunity_prediction.

L'arbre est sauvegardé après entraînement puis rechargé et affiché lors des
exécutions suivantes.
"""

import os

from data import load_dataset
from decision_tree import DecisionTreeClassifier

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "decision_tree.pkl")


def build_model():
    return DecisionTreeClassifier(
        max_depth=3,
        min_samples_split=2,
        max_branches=3,
        random_state=42,
    )


def load_or_train(X_train, y_train):
    if os.path.exists(MODEL_PATH):
        return DecisionTreeClassifier.load(MODEL_PATH)

    model = build_model()
    model.fit(X_train, y_train)
    model.save(MODEL_PATH)
    return model


def accuracy(predictions, y_test):
    return sum(prediction == target
               for prediction, target in zip(predictions, y_test)) / len(y_test)


def main():
    X_train, y_train, X_test, y_test = load_dataset()

    model = load_or_train(X_train, y_train)
    print(model)

    predictions = model.predict(X_test)
    score = accuracy(predictions, y_test)
    print(f"Précision (test): {score:.4f} ({score * 100:.2f}%)")


if __name__ == "__main__":
    main()
