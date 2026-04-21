"""
Program 03: Naive Bayes Classifier (NBC) on Olivetti Faces Dataset
==================================================================
- Download the Olivetti Face dataset (400 images, 40 classes, 64×64 pixels)
- Perform 10 random train/test splits with varying test sizes
- Apply Gaussian Naive Bayes classifier
- Report per-split accuracy and overall average accuracy
"""

import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("Loading Olivetti Faces dataset ...")
faces = fetch_olivetti_faces(shuffle=False, random_state=0)

X = faces.data     # (400, 4096)
y = faces.target   # (400,)  — 40 classes, 10 samples each

print(f"  Dataset : {X.shape[0]} samples | {X.shape[1]} features | {len(np.unique(y))} classes")
print(f"  Pixel range : [{X.min():.3f}, {X.max():.3f}]")

# ── 2. Experiment Configuration ───────────────────────────────────────────────
N_SPLITS = 10
# Vary test size across splits (20% → 40%)
test_sizes = np.linspace(0.2, 0.4, N_SPLITS)

print(f"\nRunning {N_SPLITS} random splits with test sizes: "
      f"{[f'{t:.2f}' for t in test_sizes]}")

# ── 3. Train NBC and Collect Accuracies ───────────────────────────────────────
print("\n" + "=" * 60)
print(f"  {'Split':>5}  {'Test Size':>10}  {'Train':>6}  {'Test':>5}  {'Accuracy':>10}")
print("-" * 60)

accuracies = []

for i in range(N_SPLITS):
    seed = 42 + i                   # different seed each split → random partition
    test_sz = test_sizes[i]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_sz,
        random_state=seed,
        stratify=y              # keep class proportions
    )

    gnb = GaussianNB()
    gnb.fit(X_train, y_train)
    y_pred = gnb.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

    print(f"  {i+1:>5}  {test_sz:>10.2f}  {len(X_train):>6}  {len(X_test):>5}  {acc*100:>9.2f}%")

# ── 4. Summary ────────────────────────────────────────────────────────────────
avg_acc = np.mean(accuracies)
std_acc = np.std(accuracies)
min_acc = np.min(accuracies)
max_acc = np.max(accuracies)

print("=" * 60)
print(f"\n  Average Accuracy : {avg_acc * 100:.2f}%")
print(f"  Std  Deviation   : {std_acc * 100:.2f}%")
print(f"  Min  Accuracy    : {min_acc * 100:.2f}%")
print(f"  Max  Accuracy    : {max_acc * 100:.2f}%")
print("=" * 60)
print("\nClassifier : Gaussian Naive Bayes")
print("Note       : NBC assumes feature independence — performance may be")
print("             moderate on raw 4096-dim pixel data.")
