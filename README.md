# tlbo_mlp

Basic **Teaching-Learning-Based Optimization (TLBO)** and **Multi-Layer Perceptron (MLP)** for regression and classification, implemented in pure NumPy.

Companion code for:

> S. F. Rahman, H. H. Nuha, R. G. Utomo, R. Yasirandi, A. Q. Istiqfarri, K. Sofi, S. Sutiyo, and F. Dawani,
> "Teaching-Learning-Based Optimization (TLBO) & Multi-Layer Perceptron (MLP)," *IEEE COMNETSAT*, 2026.

## Files

| File | Purpose |
|---|---|
| `tlbo_mlp.py` | `MLP`, `TLBO`, `train_tlbo`, `train_bp`, metrics, min-max scaler |
| `example_regression.py` | TLBO vs. BP on a skewed regression target (RMSE, MAE, R²) |
| `example_classification.py` | TLBO vs. BP on a 3-class problem (accuracy, softmax probabilities) |

## Requirements

```
numpy        (required)
matplotlib   (optional, convergence plot in the regression example)
```

## Usage

```python
from tlbo_mlp import MLP, train_tlbo, train_bp, rmse, r2_score, accuracy

# Regression: linear output, MSE loss
model = MLP(n_in=16, n_hidden=16, n_out=1, task="regression")
model, hist = train_tlbo(model, X_train, y_train, pop_size=30, n_iter=100)
y_pred = model.predict(X_test)
print(rmse(y_test, y_pred), r2_score(y_test, y_pred))

# Classification: softmax output, cross-entropy loss (y are integer labels 0..K-1)
clf = MLP(n_in=8, n_hidden=16, n_out=3, task="classification")
clf, hist = train_tlbo(clf, X_train, y_train, pop_size=30, n_iter=100)
print(accuracy(y_test, clf.predict(X_test)))

# Back-Propagation baseline with the same architecture
bp = MLP(n_in=16, n_hidden=16, n_out=1, task="regression")
bp, hist = train_bp(bp, X_train, y_train, lr=1e-3, epochs=500, batch_size=16)
```

`TLBO` can also minimize any function on its own:

```python
from tlbo_mlp import TLBO
sphere = lambda x: (x**2).sum()
best_x, best_f, hist = TLBO(sphere, dim=10, lb=-5, ub=5, pop_size=30, n_iter=200).optimize()
```

## How TLBO trains the MLP

All weights and biases are flattened into one vector (`MLP.get_weights()` / `set_weights()`).
TLBO treats that vector as a learner and minimizes the training loss:

* **Teacher phase** – every learner moves toward the best learner:
  `X_new = X + r · (X_teacher − T_f · X_mean)`, `T_f ∈ {1, 2}`
* **Learner phase** – every learner interacts with a random peer `j`:
  `X_new = X_i + r · (X_i − X_j)` if `f(X_i) < f(X_j)`, otherwise `X_new = X_i + r · (X_j − X_i)`
* Greedy selection keeps a move only if the loss improves.

TLBO needs no crossover, mutation, or inertia settings; only `pop_size` and `n_iter`.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{rahman2026tlbo,
  title     = {Teaching-Learning-Based Optimization ({TLBO}) \& Multi-Layer Perceptron ({MLP})},
  author    = {Rahman, Sheina Fathur and Nuha, Hilal H. and Utomo, Rio Guntur and
               Yasirandi, Rahmat and Istiqfarri, Ayu Qatrunnada and Sofi, Khalis and
               Sutiyo, Sutiyo and Dawani, Febri},
  booktitle = {Proceedings of the IEEE International Conference on Communication,
               Networks and Satellite (COMNETSAT)},
  year      = {2026},
  publisher = {IEEE}
}
```

## License

MIT
