"""
Program 01: Weighted K-Nearest Neighbor (WKNN) Classification
==============================================================
- Generate 100 random values in [0, 1]
- Label x1..x50: Class1 if xi <= 0.5, else Class2
- Classify x51..x100 using WKNN for k = 1, 2, 3, 4, 5, 20, 30
- Compute and display classification accuracy for each k
"""

import numpy as np

# ── 1. Generate 100 random values ─────────────────────────────────────────────
np.random.seed(42)
x = np.random.uniform(0, 1, 100)

# ── 2. Label training set (x1 … x50, i.e. indices 0-49) ──────────────────────
train_x = x[:50]
train_labels = np.where(train_x <= 0.5, 1, 2)   # Class1 = 1, Class2 = 2

# ── 3. Test set (x51 … x100, i.e. indices 50-99) ─────────────────────────────
test_x = x[50:]
# True labels for accuracy calculation
true_labels = np.where(test_x <= 0.5, 1, 2)


def wknn_predict(train_x, train_labels, test_point, k):
    """
    Weighted KNN prediction for a single test point.
    Weight = 1 / distance  (inverse-distance weighting).
    If a training point coincides exactly, it gets weight = infinity → instant win.
    """
    distances = np.abs(train_x - test_point)

    # Handle exact match
    zero_dist = np.where(distances == 0)[0]
    if len(zero_dist) > 0:
        return train_labels[zero_dist[0]]

    # k nearest neighbours
    nn_idx = np.argsort(distances)[:k]
    nn_dist = distances[nn_idx]
    nn_labels = train_labels[nn_idx]

    weights = 1.0 / nn_dist

    # Weighted vote
    class1_weight = np.sum(weights[nn_labels == 1])
    class2_weight = np.sum(weights[nn_labels == 2])

    return 1 if class1_weight >= class2_weight else 2


# ── 4. Classify and evaluate for each k ──────────────────────────────────────
k_values = [1, 2, 3, 4, 5, 20, 30]

print("=" * 55)
print("  Weighted K-Nearest Neighbor (WKNN) Classification")
print("=" * 55)
print(f"  Training samples : 50  |  Test samples : 50")
print("=" * 55)
print(f"{'k':>5}  {'Correct':>8}  {'Wrong':>6}  {'Accuracy':>10}")
print("-" * 55)

for k in k_values:
    predicted = np.array([wknn_predict(train_x, train_labels, tp, k) for tp in test_x])
    correct = np.sum(predicted == true_labels)
    wrong = len(true_labels) - correct
    accuracy = correct / len(true_labels) * 100
    print(f"{k:>5}  {correct:>8}  {wrong:>6}  {accuracy:>9.2f}%")

print("=" * 55)
print("\nNote: True labels are determined by the same rule (xi <= 0.5 → Class1).")
print("WKNN uses inverse-distance weighting for the k nearest training points.")
