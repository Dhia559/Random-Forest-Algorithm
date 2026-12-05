# -*- coding: utf-8 -*-
"""Random Forest sur le dataset drug_induced_autoimmunity_prediction.

Le modèle est sauvegardé après entraînement puis rechargé directement lors
des exécutions suivantes.
"""

import os
import time

from data import load_dataset
from random_forest import RandomForestClassifier

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "random_forest.pkl")


def build_model():
    return RandomForestClassifier(
        n_trees=100,
        max_depth=None,
        min_samples_split=2,
        max_features="sqrt",
        max_branches=3,
        random_state=42,
    )


def load_or_train(X_train, y_train):
    if os.path.exists(MODEL_PATH):
        return RandomForestClassifier.load(MODEL_PATH)

    model = build_model()
    model.fit(X_train, y_train)
    model.save(MODEL_PATH)
    return model


def accuracy(predictions, y_test):
    return sum(prediction == target
               for prediction, target in zip(predictions, y_test)) / len(y_test)


def main():
    start = time.time()
    X_train, y_train, X_test, y_test = load_dataset()

    model = load_or_train(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Test accuracy: {accuracy(predictions, y_test) * 100:.2f}%")
    print(f"Execution time: {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
