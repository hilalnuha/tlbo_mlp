"""
example_regression.py
Train an MLP for regression with TLBO and with Back-Propagation, then compare
RMSE, MAE and R^2 on a held-out test set.

Replace `make_data()` with your own feature matrix X and target y
(e.g. the 16 bibliometric features and citation counts from the paper).
"""
import numpy as np
from tlbo_mlp import MLP, train_tlbo, train_bp, rmse, mae, r2_score, minmax_scale


def make_data(n=600, n_features=16, seed=1):
    """Synthetic non-linear regression problem with a right-skewed target."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    signal = (np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2
              - 0.3 * X[:, 2] * X[:, 3] + 0.4 * X[:, 4])
    y = np.exp(0.5 * signal) + rng.normal(0, 0.15, n)  # skewed, like citation counts
    return X, y


if __name__ == "__main__":
    X, y = make_data()
    n_train = int(0.8 * len(y))
    X_tr, X_te, y_tr, y_te = X[:n_train], X[n_train:], y[:n_train], y[n_train:]
    X_tr, X_te = minmax_scale(X_tr, X_te)

    print("=== Back-Propagation (baseline) ===")
    bp = MLP(n_in=X.shape[1], n_hidden=16, n_out=1, task="regression", seed=0)
    bp, _ = train_bp(bp, X_tr, y_tr, lr=1e-2, epochs=500, batch_size=16, verbose=True)
    p = bp.predict(X_te)
    print(f"test  RMSE={rmse(y_te,p):.4f}  MAE={mae(y_te,p):.4f}  R2={r2_score(y_te,p):.4f}\n")

    print("=== TLBO-optimized MLP ===")
    tl = MLP(n_in=X.shape[1], n_hidden=16, n_out=1, task="regression", seed=0)
    tl, hist = train_tlbo(tl, X_tr, y_tr, pop_size=30, n_iter=300, bound=2.0, verbose=True)
    p = tl.predict(X_te)
    print(f"test  RMSE={rmse(y_te,p):.4f}  MAE={mae(y_te,p):.4f}  R2={r2_score(y_te,p):.4f}")

    # Optional convergence plot
    try:
        import matplotlib.pyplot as plt
        plt.plot(hist["best"], label="Global best loss")
        plt.plot(hist["mean"], label="Population mean loss")
        plt.xlabel("Iteration"); plt.ylabel("MSE (train)"); plt.title("TLBO convergence")
        plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig("tlbo_regression_convergence.png", dpi=150)
        print("saved tlbo_regression_convergence.png")
    except ImportError:
        pass
