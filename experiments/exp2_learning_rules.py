"""Exp 2: Learning mechanisms - Hebbian, Perceptron, Delta (LMS), Competitive,
and gradient-descent optimisers (SGD, Momentum, Adam)."""
import numpy as np

X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float)
Y = np.array([-1, -1, -1, 1], float)          # bipolar AND gate
Xb = np.c_[X, np.ones(4)]                     # add bias column


def hebbian():
    w = np.zeros(3)
    for x, y in zip(Xb, Y):
        w += x * y                            # "fire together, wire together"
    return w


def perceptron(lr=0.1, epochs=20):
    w = np.zeros(3)
    for _ in range(epochs):
        for x, y in zip(Xb, Y):
            if np.sign(w @ x) != y:           # update only on mistakes
                w += lr * y * x
    return w


def delta(lr=0.05, epochs=100):
    w = np.zeros(3)
    for _ in range(epochs):
        for x, y in zip(Xb, Y):
            w += lr * (y - w @ x) * x         # update on the size of the error
    return w


def competitive(lr=0.2, epochs=30):
    """Unsupervised winner-take-all: two neurons discover two clusters."""
    rng = np.random.default_rng(0)
    data = np.r_[rng.normal([0, 0], .3, (50, 2)), rng.normal([3, 3], .3, (50, 2))]
    w = data[[0, 99]].copy()
    for _ in range(epochs):
        for x in rng.permutation(data):
            k = np.argmin(((w - x) ** 2).sum(1))
            w[k] += lr * (x - w[k])
        lr *= 0.9
    return w


def optimisers(steps=200):
    """Same badly-scaled bowl f(w) = w0^2 + 25*w1^2, three optimisers."""
    grad = lambda w: np.array([2 * w[0], 50 * w[1]])
    result = {}
    for name in ("SGD", "Momentum", "Adam"):
        w, m, v = np.array([5.0, 2.0]), np.zeros(2), np.zeros(2)
        for t in range(1, steps + 1):
            g = grad(w)
            if name == "SGD":
                w -= 0.01 * g
            elif name == "Momentum":
                m = 0.9 * m + g
                w -= 0.005 * m
            else:
                m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
                w -= 0.1 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        result[name] = w[0] ** 2 + 25 * w[1] ** 2
    return result


if __name__ == "__main__":
    for f in (hebbian, perceptron, delta):
        w = f()
        print(f"{f.__name__:11s} weights {np.round(w, 3)}  accuracy {(np.sign(Xb @ w) == Y).mean():.0%}")
    print("competitive cluster centres:\n", np.round(competitive(), 2))
    for k, v in optimisers().items():
        print(f"{k:9s} final loss {v:.2e}")
