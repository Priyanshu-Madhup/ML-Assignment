"""
Program 02: Decision Tree on Olivetti Faces Dataset
=====================================================
- Download the Olivetti Face dataset (400 images, 40 classes, 64×64 pixels)
- Split into train and test sets
- Build a Decision Tree classifier on training data
- Evaluate on test data and report accuracy + classification report
"""

import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── 1. Load Olivetti Faces Dataset ────────────────────────────────────────────
print("Loading Olivetti Faces dataset ...")
faces = fetch_olivetti_faces(shuffle=True, random_state=42)

X = faces.data          # shape: (400, 4096)  — flattened 64×64 pixel images
y = faces.target        # shape: (400,)        — class labels 0-39

print(f"  Dataset shape  : {X.shape}")
print(f"  Labels shape   : {y.shape}")
print(f"  Classes        : {len(np.unique(y))}  (one per person)")
print(f"  Pixel range    : [{X.min():.3f}, {X.max():.3f}]")

# ── 2. Train / Test Split ─────────────────────────────────────────────────────
# Using 80% train, 20% test; stratified to keep class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n  Training samples : {X_train.shape[0]}")
print(f"  Test     samples : {X_test.shape[0]}")

# ── 3. Build Decision Tree Classifier ─────────────────────────────────────────
print("\nTraining Decision Tree ...")
dt = DecisionTreeClassifier(
    criterion="gini",        # Gini impurity for splitting
    splitter="best",         # Best split at each node
    max_depth=None,          # Grow full tree
    min_samples_split=2,
    random_state=42
)
dt.fit(X_train, y_train)

print(f"  Tree depth (actual) : {dt.get_depth()}")
print(f"  Number of leaves    : {dt.get_n_leaves()}")

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
y_pred = dt.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("  Decision Tree — Olivetti Faces Results")
print("=" * 60)
print(f"  Test Accuracy : {accuracy * 100:.2f}%")
print("=" * 60)

print("\nClassification Report (first 10 classes shown):")
report = classification_report(y_test, y_pred, zero_division=0)
print(report)

# Confusion matrix summary
cm = confusion_matrix(y_test, y_pred)
correct_per_class = np.diag(cm)
print(f"Avg correct per class : {correct_per_class.mean():.2f} / {len(y_test)/len(np.unique(y)):.1f}")
print("\nNote: Decision Tree trained on 4096-dimensional raw pixel features.")
print("Accuracy may improve with PCA pre-processing (see program05.py).")
