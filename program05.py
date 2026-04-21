"""
Program 05: PCA Dimensionality Reduction on Olivetti Faces Dataset
==================================================================
Dataset  : Olivetti Faces (400 images, 40 classes, 4096 features each)
Task     : Reduce dimension from 4096 → 400 using PCA.
           After reduction, train and evaluate classifiers on the test set.
           Vary test size across splits and report average accuracy.

Two classifiers compared:
  (a) K-Nearest Neighbor (KNN)
  (b) Support Vector Machine (SVM with RBF kernel)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                    # non-interactive backend
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# ── 1. Load Olivetti Faces ─────────────────────────────────────────────────────
print("Loading Olivetti Faces dataset ...")
faces = fetch_olivetti_faces(shuffle=True, random_state=42)

X = faces.data    # (400, 4096)
y = faces.target  # (400,)

print(f"  Original shape   : {X.shape}")
print(f"  Classes          : {len(np.unique(y))}")
print(f"  Pixel value range: [{X.min():.3f}, {X.max():.3f}]")

# ── 2. PCA: 4096 → 400 ────────────────────────────────────────────────────────
N_COMPONENTS = 400

print(f"\nApplying PCA: {X.shape[1]} → {N_COMPONENTS} components ...")

# Fit PCA on the full dataset to understand explained variance
scaler_full = StandardScaler()
X_scaled_full = scaler_full.fit_transform(X)

pca_full = PCA(n_components=N_COMPONENTS, random_state=42)
pca_full.fit(X_scaled_full)

explained_var = np.sum(pca_full.explained_variance_ratio_) * 100
print(f"  Variance explained by {N_COMPONENTS} components : {explained_var:.2f}%")

# ── 3. Experiment: 10 Random Splits, Varying Test Sizes ──────────────────────
N_SPLITS = 10
test_sizes = np.linspace(0.2, 0.4, N_SPLITS)

classifiers = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale", random_state=42),
}

results = {name: [] for name in classifiers}

print(f"\nRunning {N_SPLITS} splits (test size {test_sizes[0]:.2f} → {test_sizes[-1]:.2f}) ...")
print("\n" + "=" * 72)
print(f"  {'Split':>5}  {'TestSz':>7}  {'Train':>6}  {'Test':>5}  "
      f"{'KNN Acc':>10}  {'SVM Acc':>10}")
print("-" * 72)

for i in range(N_SPLITS):
    seed = 42 + i
    test_sz = test_sizes[i]

    # Split raw data
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y,
        test_size=test_sz,
        random_state=seed,
        stratify=y
    )

    # Scale (fit on train only)
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)

    # PCA (fit on train only) → 400 components
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    X_tr_pca = pca.fit_transform(X_tr_sc)
    X_te_pca  = pca.transform(X_te_sc)

    row_accs = {}
    for name, clf in classifiers.items():
        clf_clone = type(clf)(**clf.get_params())   # fresh instance each split
        clf_clone.fit(X_tr_pca, y_tr)
        acc = accuracy_score(y_te, clf_clone.predict(X_te_pca))
        results[name].append(acc)
        row_accs[name] = acc

    knn_acc = row_accs["KNN (k=5)"]
    svm_acc = row_accs["SVM (RBF)"]
    print(f"  {i+1:>5}  {test_sz:>7.2f}  {len(X_tr):>6}  {len(X_te):>5}  "
          f"{knn_acc*100:>9.2f}%  {svm_acc*100:>9.2f}%")

# ── 4. Summary ────────────────────────────────────────────────────────────────
print("=" * 72)
print(f"\n  PCA Dimension Reduction: 4096 → {N_COMPONENTS}")
print(f"  Explained Variance     : {explained_var:.2f}%\n")
print("  AVERAGE ACCURACY SUMMARY")
print("-" * 45)
print(f"  {'Classifier':>15}  {'Avg Acc':>10}  {'Std Dev':>10}")
print("-" * 45)
for name, accs in results.items():
    print(f"  {name:>15}  {np.mean(accs)*100:>9.2f}%  {np.std(accs)*100:>9.2f}%")
print("=" * 45)

# ── 5. Save Explained Variance Plot ───────────────────────────────────────────
cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, N_COMPONENTS + 1), cumvar, color="#5B7FFF", linewidth=2)
ax.axhline(y=explained_var, color="#FF6B6B", linestyle="--",
           label=f"{explained_var:.1f}% at {N_COMPONENTS} components")
ax.set_xlabel("Number of PCA Components")
ax.set_ylabel("Cumulative Explained Variance (%)")
ax.set_title("PCA: Cumulative Explained Variance — Olivetti Faces")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plot_path = "program05_pca_variance.png"
plt.savefig(plot_path, dpi=120)
print(f"\nVariance plot saved → {plot_path}")
print("\nNote: PCA fitted on training split only to avoid data leakage.")
