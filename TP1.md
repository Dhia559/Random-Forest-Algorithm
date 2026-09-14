# Project Report: The Random Forest Algorithm (ALGO)

## 1. Objective of the Project

Study and formally present the **Random Forest** algorithm: define the problem it solves, describe it formally with pseudocode, discuss its pros/cons, and hand-trace its execution on a small dataset.

---

## 2. The Problem Solved by the Algorithm

**Definition:** Random Forest is a machine learning algorithm that combines multiple decision trees to provide more stable and accurate predictions. It improves scalability and reduces the risk of overfitting compared to using a single decision tree.

**Applications:** medical diagnosis, credit scoring & fraud detection, bioinformatics (gene selection), image/land-cover classification, customer churn prediction, stock trend prediction.

**Related algorithms solving the same problem:** Decision Trees (CART, C4.5), Bagging, Boosting methods (AdaBoost, Gradient Boosting, XGBoost, LightGBM)
---

## 3. The Random Forest Algorithm

### 3.1 Formal Description

Given training set D (N examples, p features), number of trees B, and features-per-split m :

For each tree b = 1..B: draw a **bootstrap sample** Dᵦ (size N, with replacement); grow an unpruned tree Tᵦ where each split considers only a random subset of m features, chosen to minimize the **Gini index**: Gini = 1 − Σₖ pₖ².

**Prediction:** classification → majority vote of {T₁(x),…,T_B(x)}; regression → average.

### 3.2 Pseudocode

```
ALGORITHM RandomForest_Train(D, B, m)
Forest <- []
FOR b = 1 TO B:
    D_b <- BootstrapSample(D, N)          # sample N examples with replacement
    Forest.append(BuildTree(D_b, m))
RETURN Forest

FUNCTION BuildTree(D, m)
IF StoppingCriterion(D): RETURN Leaf(MajorityClass(D))
F <- RandomSubset(AllFeatures, m)          # pick m features at random
(f*, t*) <- BestSplit(D, F)                # split minimizing weighted Gini
RETURN Node(f*, t*, BuildTree(D_left,m), BuildTree(D_right,m))

FUNCTION Predict(x, Forest)
votes <- [T.Predict(x) for T in Forest]
RETURN MajorityVote(votes)   # or Average(votes) for regression
```

### 3.3 Main Steps

1. **Bootstrap sampling** — each tree trains on a random resample of the data (~37% left out as out-of-bag/OOB, usable for validation).
2. **Random feature selection** — each split considers only m of the p features, decorrelating the trees.
3. **Tree construction** — recursively split on the feature/threshold minimizing impurity until a stopping condition (pure node, max depth, etc.).
4. **Aggregation** — combine all trees' outputs by majority vote (classification) or averaging (regression).

### 3.4 Advantages / Disadvantages

- **Advantages:** high accuracy with little tuning; robust to noise/outliers; low overfitting vs. a single tree; handles numeric & categorical data; gives feature importance; parallelizable.
- **Disadvantages:** less interpretable ("black box"); memory/compute heavy with many trees; slower prediction than a single tree; often outperformed by tuned boosting (e.g., XGBoost) on tabular data.

### 3.5 Hand-Trace on a Small Dataset

Dataset (N=8, p=2): predict **Play** from **Outlook** and **Temperature**.

| ID | Outlook | Temp | Play |
|---|---|---|---|
|1|Sunny|Hot|No|
|2|Sunny|Hot|No|
|3|Sunny|Cold|Yes|
|4|Rainy|Hot|Yes|
|5|Rainy|Hot|Yes|
|6|Rainy|Cold|Yes|
|7|Rainy|Cold|No|
|8|Sunny|Cold|No|

Use m = 1 feature/split, B = 2 trees.

**Tree 1** — bootstrap {1,2,2,4,5,6,7,7}. Root splits on **Outlook**:
- Sunny {1,2,2} → all "No" → Gini = 0 → **Leaf: No**
- Rainy {4,5,6,7,7} → 3 Yes/2 No → Gini = 0.48 → split on **Temperature**: Hot{4,5}→pure **Yes**; Cold{6,7,7}→majority **No**

```
Outlook? ── Sunny → No
        └── Rainy → Temp? ── Hot → Yes
                           └── Cold → No
```

**Tree 2** — bootstrap {1,3,3,4,6,7,8,8}. Root splits on **Temperature**:
- Hot {1,4,8,8} → split on Outlook: Sunny→**No**, Rainy→**Yes**
- Cold {3,3,6,7} → split on Outlook: Sunny→**Yes**, Rainy (tie 1-1)→**Yes**

```
Temp? ── Hot  → Outlook? ── Sunny → No
       │                  └── Rainy → Yes
       └── Cold → Outlook? ── Sunny → Yes
                            └── Rainy → Yes
```

**Prediction for new point (Outlook=Rainy, Temperature=Hot):**
Tree 1 → Yes; Tree 2 → Yes → **Majority vote: "Yes"**

This shows the four mechanics in action: bootstrap resampling, random feature selection per split, Gini-based tree growing, and vote-based aggregation.

---

## Conclusion

Random Forest reduces the variance/overfitting of single decision trees by combining many trees trained on bootstrap samples with random feature subsets, then aggregating their predictions by vote or average — as demonstrated step by step in the trace above.