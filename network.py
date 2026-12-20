"""A two-hidden-layer regressor with explicit NumPy derivatives."""
import numpy as np


class Network:
    def __init__(self, sizes=(8, 32, 16, 1), seed=42):
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros((1, b)) for b in sizes[1:]]

    def forward(self, x):
        activations, pre = [x], []
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w + b
            pre.append(z)
            activations.append(np.maximum(z, 0) if i < len(self.weights) - 1 else z)
        return activations[-1], (activations, pre)

    def loss_grad(self, x, y):
        pred, (a, z) = self.forward(x)
        loss = np.mean((pred - y) ** 2)
        delta = 2 * (pred - y) / y.size
        dw, db = [None] * len(self.weights), [None] * len(self.weights)
        for i in reversed(range(len(self.weights))):
            dw[i] = a[i].T @ delta
            db[i] = delta.sum(axis=0, keepdims=True)
            if i:
                delta = (delta @ self.weights[i].T) * (z[i - 1] > 0)
        return float(loss), dw, db

    def step(self, dw, db, lr):
        for w, b, gw, gb in zip(self.weights, self.biases, dw, db):
            w -= lr * gw
            b -= lr * gb


def gradient_check(net, x, y, eps=1e-6, count=30):
    _, dw, db = net.loss_grad(x, y)
    rng = np.random.default_rng(9)
    errors = []
    for p, g in zip(net.weights + net.biases, dw + db):
        for flat in rng.choice(p.size, min(count, p.size), replace=False):
            idx = np.unravel_index(flat, p.shape)
            old = p[idx]
            p[idx] = old + eps
            plus = np.mean((net.forward(x)[0] - y) ** 2)
            p[idx] = old - eps
            minus = np.mean((net.forward(x)[0] - y) ** 2)
            p[idx] = old
            errors.append(abs((plus - minus) / (2 * eps) - g[idx]))
    return {"coordinates": len(errors), "max_absolute_error": float(max(errors)),
            "mean_absolute_error": float(np.mean(errors))}
