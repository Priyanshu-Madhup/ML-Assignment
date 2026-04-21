"""
Program 04: K-Means Feature Clustering for Dimensionality Reduction
    on Wisconsin Breast Cancer Dataset
=====================================================================
Dataset  : sklearn breast_cancer  (569 samples, 30 features, 2 classes)
Task 1   : Cluster the 30 features into 12, 20, and 30 clusters using K-Means.
           Each sample is re-encoded as the cluster-centroid distances (or
           cluster-mean values), then an SVM classifier is trained on the
           reduced representation.
Split    : train_size = 0.8  →  10 random splits, report average accuracy.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("Loading Wisconsin Breast Cancer dataset ...")
data = load_breast_cancer()
X = data.data       # (569, 30)
y = data.target     # (569,)  — 0: malignant, 1: benign

print(f"  Samples  : {X.shape[0]}")
print(f"  Features : {X.shape[1]}")
print(f"  Classes  : {list(data.target_names)}")

# ── 2. Helpers ────────────────────────────────────────────────────────────────

def feature_clustering_transform(X_src, n_clusters, random_state=0):
    """
    Cluster the *features* (columns) of X into n_clusters groups using K-Means.
    Each cluster is represented by the mean value across its member features.
    Returns X_reduced of shape (n_samples, n_clusters).
    """
    # Transpose: treat each feature as a point in (n_samples,)-dim space
    X_T = X_src.T                         # shape: (30, n_samples)

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(X_T)

    # Build reduced matrix: for each cluster, average the member features
    X_reduced = np.zeros((X_src.shape[0], n_clusters))
    for c in range(n_clusters):
        member_cols = np.where(km.labels_ == c)[0]
        X_reduced[:, c] = X_src[:, member_cols].mean(axis=1)

    return X_reduced


N_SPLITS = 10
cluster_options = [12, 20, 30]

# ── 3. Experiment ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Task 1 — K-Means Feature Clustering → SVM Classifier")
print("=" * 65)
print(f"  {'Clusters':>8}  {'Split':>5}  {'Train':>6}  {'Test':>5}  {'Accuracy':>10}")
print("-" * 65)

results = {}   # cluster_count → list of accuracies

for n_clusters in cluster_options:
    accs = []
    for i in range(N_SPLITS):
        seed = 7 + i

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            train_size=0.8,
            random_state=seed,
            stratify=y
        )

        # Scale features before clustering
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)

        # Feature clustering (fit on train, apply same cluster map to test)
        # We fit KMeans on train features (transposed), then map test by labels
        X_T_train = X_train_sc.T                           # (30, n_train)
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        km.fit(X_T_train)
        labels = km.labels_                                # cluster id per feature

        X_train_r = np.zeros((X_train_sc.shape[0], n_clusters))
        X_test_r  = np.zeros((X_test_sc.shape[0],  n_clusters))
        for c in range(n_clusters):
            cols = np.where(labels == c)[0]
            if len(cols) == 0:
                continue
            X_train_r[:, c] = X_train_sc[:, cols].mean(axis=1)
            X_test_r[:, c]  = X_test_sc[:, cols].mean(axis=1)

        # Classifier
        clf = SVC(kernel="rbf", C=1.0, random_state=seed)
        clf.fit(X_train_r, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test_r))
        accs.append(acc)

        print(f"  {n_clusters:>8}  {i+1:>5}  {len(X_train):>6}  {len(X_test):>5}  {acc*100:>9.2f}%")

    results[n_clusters] = accs

# ── 4. Summary ────────────────────────────────────────────────────────────────
print("=" * 65)
print("\n  AVERAGE ACCURACY SUMMARY")
print("-" * 40)
print(f"  {'Clusters':>8}  {'Avg Acc':>10}  {'Std Dev':>10}")
print("-" * 40)
for n_clusters, accs in results.items():
    print(f"  {n_clusters:>8}  {np.mean(accs)*100:>9.2f}%  {np.std(accs)*100:>9.2f}%")
print("=" * 40)
print("\nClassifier : SVM (RBF kernel)")
print("Strategy   : K-Means clusters features (not samples).")
print("             Each cluster → its mean value becomes a new feature.")
