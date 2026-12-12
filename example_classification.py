"""
example_classification.py
Train an MLP classifier (softmax output, cross-entropy loss) with TLBO and with
Back-Propagation, then compare test accuracy.

Replace `make_data()` with your own X and integer class labels y (0..K-1).
"""
import numpy as np
from tlbo_mlp import MLP, train_tlbo, train_bp, accuracy, minmax_scale


def make_data(n=600, n_features=8, n_classes=3, seed=2):
    """Synthetic 3-class problem: Gaussian blobs with some overlap."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.5, size=(n_classes, n_features))
    y = rng.integers(0, n_classes, n)
    X = centers[y] + rng.normal(size=(n, n_features))
    return X, y


if __name__ == "__main__":
    X, y = make_data()
    n_classes = int(y.max()) + 1
    n_train = int(0.8 * len(y))
    X_tr, X_te, y_tr, y_te = X[:n_train], X[n_train:], y[:n_train], y[n_train:]
    X_tr, X_te = minmax_scale(X_tr, X_te)

    print("=== Back-Propagation (baseline) ===")
    bp = MLP(n_in=X.shape[1], n_hidden=16, n_out=n_classes, task="classification", seed=0)
    bp, _ = train_bp(bp, X_tr, y_tr, lr=5e-2, epochs=300, batch_size=16, verbose=True)
    print(f"test accuracy = {accuracy(y_te, bp.predict(X_te)):.4f}\n")

    print("=== TLBO-optimized MLP ===")
    tl = MLP(n_in=X.shape[1], n_hidden=16, n_out=n_classes, task="classification", seed=0)
    tl, hist = train_tlbo(tl, X_tr, y_tr, pop_size=30, n_iter=100, bound=3.0, verbose=True)
    print(f"test accuracy = {accuracy(y_te, tl.predict(X_te)):.4f}")
    print("class probabilities for first 3 test samples:\n", np.round(tl.predict_proba(X_te[:3]), 3))
