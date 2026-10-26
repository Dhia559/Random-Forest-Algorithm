
import time
import numpy as np
import pandas as pd
from decision_tree import DecisionTreeClassifier

# Parameters
MAX_DEPTH = 3
MIN_SAMPLES_SPLIT = 7

# Start timer
start = time.time()

# Load datasets
train = pd.read_csv(
    "drug_induced_autoimmunity_prediction/DIA_trainingset_RDKit_descriptors.csv"
)
test = pd.read_csv(
    "drug_induced_autoimmunity_prediction/DIA_testset_RDKit_descriptors.csv"
)

# Separate features (X) and labels (y)
X_train = train.drop(columns=["Label", "SMILES"], errors="ignore")
y_train = train["Label"].astype(int)

X_test = test.drop(columns=["Label", "SMILES"], errors="ignore")
y_test = test["Label"].astype(int)

# Ensure training and test data use the same features in the same order
X_test = X_test.reindex(columns=X_train.columns)

# Convert features to numeric values
X_train = X_train.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
X_test = X_test.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()

y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

# Train the decision tree
model = DecisionTreeClassifier(
    max_depth=MAX_DEPTH,
    min_samples_split=MIN_SAMPLES_SPLIT
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = np.mean(np.array(predictions) == y_test)

print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Execution time: {time.time() - start:.2f} seconds")
l