import random


class Node:
    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.prediction = None

    def is_leaf(self):
        return self.left is None and self.right is None


class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        max_features=None,
        random_state=None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = random.Random(random_state)

        self.root = None
        self.classes_ = None
        self.encoding = None

    def fit(self, X, y):
        if len(X) == 0:
            raise ValueError("X is empty: the tree cannot be trained.")

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows.")

        if any(len(row) != len(X[0]) for row in X):
            raise ValueError("All rows in X must have the same number of features.")

        X = [list(row) for row in X]
        y = list(y)

        self.classes_ = sorted(set(y), key=str)
        self.encoding = {label: i for i, label in enumerate(self.classes_)}
        y_encoded = [self.encoding[label] for label in y]

        self.root = self._build_tree(X, y_encoded, depth=0)
        return self

    def _build_tree(self, X, y, depth):
        node = Node()

        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1

        majority_class = max(counts, key=counts.get)
        node.prediction = majority_class

        # Stop if this node contains only one class
        if len(counts) == 1:
            return node

        # Stop if there are too few samples to split
        if len(X) < self.min_samples_split:
            return node

        # Stop if the maximum depth has been reached
        if self.max_depth is not None and depth >= self.max_depth:
            return node

        # Find the best split for this node
        split = self._best_split(X, y)

        if split is None:
            return node

        feature, threshold, _gain = split

        left_X, left_y = [], []
        right_X, right_y = [], []

        # Keep each feature row aligned with its corresponding label
        for i, row in enumerate(X):
            if row[feature] < threshold:
                left_X.append(row)
                left_y.append(y[i])
            else:
                right_X.append(row)
                right_y.append(y[i])

        # Safety check: avoid an empty child
        if not left_X or not right_X:
            return node

        node.feature = feature
        node.threshold = threshold
        node.left = self._build_tree(left_X, left_y, depth + 1)
        node.right = self._build_tree(right_X, right_y, depth + 1)

        return node

    def predict(self, X):
        if self.root is None:
            raise RuntimeError("The model has not been trained. Call fit() first.")

        predictions = []

        for row in X:
            leaf = self._predict_row(row)
            predictions.append(self.classes_[leaf.prediction])

        return predictions

    def _predict_row(self, row):
        node = self.root

        while not node.is_leaf():
            if row[node.feature] < node.threshold:
                node = node.left
            else:
                node = node.right

        return node

    def _gini(self, labels):
        if not labels:
            return 0.0

        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1

        total = len(labels)
        sum_squared_probabilities = sum(
            (count / total) ** 2 for count in counts.values()
        )

        return 1.0 - sum_squared_probabilities

    def _weighted_gini(self, left, right):
        total = len(left) + len(right)

        if total == 0:
            return 0.0

        left_weight = len(left) / total
        right_weight = len(right) / total

        return (
            left_weight * self._gini(left)
            + right_weight * self._gini(right)
        )

    def _best_split(self, X, y):
        parent_gini = self._gini(y)
        best_gain = 0.0
        best_split = None

        # Consider all features unless max_features limits the number
        features = list(range(len(X[0])))

        if self.max_features is not None and self.max_features < len(features):
            number = max(1, self.max_features)
            features = self.rng.sample(features, number)

        for feature in features:
            values = sorted(set(row[feature] for row in X))

            # A constant feature cannot split this node
            if len(values) < 2:
                continue

            # Test the midpoint between each pair of distinct values
            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2.0

                left_y = []
                right_y = []

                for row, label in zip(X, y):
                    if row[feature] < threshold:
                        left_y.append(label)
                    else:
                        right_y.append(label)

                gain = parent_gini - self._weighted_gini(left_y, right_y)

                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold, gain)

        return best_split
