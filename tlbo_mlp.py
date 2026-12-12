"""
tlbo_mlp.py
===========
Basic Teaching-Learning-Based Optimization (TLBO) and Multi-Layer Perceptron (MLP)
for regression and classification, implemented with NumPy only.

Companion code for:
    "Teaching-Learning-Based Optimization (TLBO) & Multi-Layer Perceptron (MLP)",
    S. F. Rahman, H. H. Nuha, et al., IEEE COMNETSAT 2026.

Overview
--------
MLP          : single-hidden-layer feedforward network.
               task="regression"      -> linear output, MSE loss
               task="classification"  -> softmax output, cross-entropy loss
TLBO         : parameter-free population metaheuristic (Teacher + Learner phases)
               that minimizes an arbitrary objective f(x) over a bounded vector x.
train_tlbo   : trains an MLP by letting TLBO search its flattened weight vector.
train_bp     : conventional mini-batch Back-Propagation baseline for comparison.

Quick start
-----------
    from tlbo_mlp import MLP, train_tlbo, rmse, r2_score
    model = MLP(n_in=16, n_hidden=16, task="regression")
    model, hist = train_tlbo(model, X_train, y_train, pop_size=30, n_iter=100)
    y_pred = model.predict(X_test)
    print(rmse(y_test, y_pred), r2_score(y_test, y_pred))
"""

from __future__ import annotations
import numpy as np

# ----------------------------------------------------------------------------
# Activation functions
# ----------------------------------------------------------------------------

def relu(z):            return np.maximum(0.0, z)
def relu_grad(z):       return (z > 0).astype(z.dtype)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Multi-Layer Perceptron
# ----------------------------------------------------------------------------

class MLP:
    """
    Single-hidden-layer MLP:  x -> ReLU(W1 x + b1) -> (W2 h + b2) -> output

    Parameters
    ----------
    n_in      : number of input features
    n_hidden  : number of hidden neurons (paper uses 16)
    n_out     : number of outputs (1 for regression; number of classes for classification)
    task      : "regression" or "classification"
    seed      : random seed for weight initialization
    """

    def __init__(self, n_in, n_hidden=16, n_out=1, task="regression", seed=0):
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'")
        if task == "classification" and n_out < 2:
            raise ValueError("classification requires n_out >= 2 (one-hot / softmax)")
        self.n_in, self.n_hidden, self.n_out, self.task = n_in, n_hidden, n_out, task
        rng = np.random.default_rng(seed)
        # He initialization for ReLU hidden layer
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(1.0 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    # ---- weight-vector interface (used by metaheuristics) -------------------
    @property
    def n_params(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def get_weights(self) -> np.ndarray:
        """Flatten all weights and biases into one 1-D vector."""
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2])

    def set_weights(self, w: np.ndarray) -> None:
        """Load a flat vector back into W1, b1, W2, b2."""
        i = 0
        for name, arr in (("W1", self.W1), ("b1", self.b1), ("W2", self.W2), ("b2", self.b2)):
            n = arr.size
            setattr(self, name, w[i:i + n].reshape(arr.shape).copy())
            i += n

    # ---- forward pass -------------------------------------------------------
    def forward(self, X):
        """Returns (z1, h, out). `out` is raw linear output or softmax probabilities."""
        z1 = X @ self.W1 + self.b1
        h = relu(z1)
        z2 = h @ self.W2 + self.b2
        out = softmax(z2) if self.task == "classification" else z2
        return z1, h, out

    def predict(self, X):
        """Regression -> shape (n,) values.  Classification -> shape (n,) class labels."""
        out = self.forward(X)[2]
        if self.task == "classification":
            return out.argmax(axis=1)
        return out.ravel() if self.n_out == 1 else out

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba is only for classification")
        return self.forward(X)[2]

    # ---- loss -----------------------------------------------------------------
    def loss(self, X, Y):
        """MSE for regression, mean cross-entropy for classification (Y one-hot)."""
        out = self.forward(X)[2]
        if self.task == "classification":
            return -np.mean(np.sum(Y * np.log(out + 1e-12), axis=1))
        return np.mean((out - Y) ** 2)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def one_hot(y, n_classes=None):
    y = np.asarray(y).astype(int).ravel()
    n_classes = n_classes or int(y.max()) + 1
    Y = np.zeros((y.size, n_classes))
    Y[np.arange(y.size), y] = 1.0
    return Y

def _as_target_matrix(model, y):
    """Shape targets to what the model's loss expects."""
    if model.task == "classification":
        return one_hot(y, model.n_out)
    y = np.asarray(y, dtype=float)
    return y.reshape(-1, 1) if y.ndim == 1 else y


# ----------------------------------------------------------------------------
# Teaching-Learning-Based Optimization
# ----------------------------------------------------------------------------

class TLBO:
    """
    Teaching-Learning-Based Optimization (Rao, Savsani & Vakharia, 2011).

    Minimizes f(x) for x in [lb, ub]^dim with NO algorithm-specific parameters
    (only population size and number of iterations).

    Teacher phase:  X_new = X + r * (X_teacher - T_f * X_mean),  T_f in {1, 2}
    Learner phase:  X_new = X_i + r * (X_i - X_j)  if f(X_i) < f(X_j)
                    X_new = X_i + r * (X_j - X_i)  otherwise
    Greedy selection keeps a move only if it improves the objective.
    """

    def __init__(self, objective, dim, lb=-1.0, ub=1.0, pop_size=30, n_iter=100,
                 seed=0, verbose=False):
        self.f, self.dim = objective, dim
        self.lb, self.ub = np.full(dim, lb, float), np.full(dim, ub, float)
        self.pop_size, self.n_iter = pop_size, n_iter
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose
        self.history = {"best": [], "mean": []}

    def _clip(self, X):
        return np.clip(X, self.lb, self.ub)

    def optimize(self):
        rng = self.rng
        X = rng.uniform(self.lb, self.ub, (self.pop_size, self.dim))
        F = np.array([self.f(x) for x in X])

        for it in range(self.n_iter):
            # ---------------- Teacher phase ----------------
            teacher = X[F.argmin()]
            mean = X.mean(axis=0)
            for i in range(self.pop_size):
                Tf = rng.integers(1, 3)                      # 1 or 2
                r = rng.random(self.dim)
                x_new = self._clip(X[i] + r * (teacher - Tf * mean))
                f_new = self.f(x_new)
                if f_new < F[i]:
                    X[i], F[i] = x_new, f_new

            # ---------------- Learner phase ----------------
            for i in range(self.pop_size):
                j = rng.integers(self.pop_size)
                while j == i:
                    j = rng.integers(self.pop_size)
                r = rng.random(self.dim)
                if F[i] < F[j]:
                    x_new = X[i] + r * (X[i] - X[j])
                else:
                    x_new = X[i] + r * (X[j] - X[i])
                x_new = self._clip(x_new)
                f_new = self.f(x_new)
                if f_new < F[i]:
                    X[i], F[i] = x_new, f_new

            self.history["best"].append(F.min())
            self.history["mean"].append(F.mean())
            if self.verbose and (it % max(1, self.n_iter // 10) == 0 or it == self.n_iter - 1):
                print(f"iter {it+1:4d}/{self.n_iter}  best={F.min():.6f}  mean={F.mean():.6f}")

        best = F.argmin()
        return X[best].copy(), F[best], self.history


# ----------------------------------------------------------------------------
# Training routines
# ----------------------------------------------------------------------------

def train_tlbo(model: MLP, X, y, pop_size=30, n_iter=100, bound=1.0, seed=0, verbose=False):
    """
    Train an MLP with TLBO by searching its flattened weight vector.

    Returns (model, history) where history has per-iteration 'best' and 'mean' loss.
    """
    Y = _as_target_matrix(model, y)

    def objective(w):
        model.set_weights(w)
        return model.loss(X, Y)

    tlbo = TLBO(objective, dim=model.n_params, lb=-bound, ub=bound,
                pop_size=pop_size, n_iter=n_iter, seed=seed, verbose=verbose)
    best_w, best_f, hist = tlbo.optimize()
    model.set_weights(best_w)
    return model, hist


def train_bp(model: MLP, X, y, lr=1e-3, epochs=500, batch_size=16, seed=0, verbose=False):
    """
    Conventional mini-batch Back-Propagation (gradient descent) baseline.

    Returns (model, history) where history has per-epoch training loss.
    """
    rng = np.random.default_rng(seed)
    Y = _as_target_matrix(model, y)
    n = X.shape[0]
    history = {"loss": []}

    for ep in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            Xb, Yb = X[b], Y[b]
            z1, h, out = model.forward(Xb)
            m = Xb.shape[0]
            # dL/dz2 is (out - Y)/m for both MSE (×2 folded into lr) and softmax-CE
            dz2 = (out - Yb) / m
            dW2 = h.T @ dz2
            db2 = dz2.sum(axis=0)
            dh = dz2 @ model.W2.T
            dz1 = dh * relu_grad(z1)
            dW1 = Xb.T @ dz1
            db1 = dz1.sum(axis=0)
            model.W1 -= lr * dW1; model.b1 -= lr * db1
            model.W2 -= lr * dW2; model.b2 -= lr * db2
        L = model.loss(X, Y)
        history["loss"].append(L)
        if verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
            print(f"epoch {ep+1:4d}/{epochs}  loss={L:.6f}")
    return model, history


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def rmse(y_true, y_pred):
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_score(y_true, y_pred):
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

def accuracy(y_true, y_pred):
    return float(np.mean(np.ravel(y_true) == np.ravel(y_pred)))

def minmax_scale(X_train, *others):
    """Min-max scale to [0,1] using training-set statistics (as in the paper)."""
    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    scaled = [(X_train - lo) / span] + [(X - lo) / span for X in others]
    return scaled[0] if not others else tuple(scaled)
