"""Exp 1: A neural network with NO libraries (only Python's math and random)."""
import math
import random


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def train(data, hidden=4, lr=0.5, epochs=5000, seed=1):
    random.seed(seed)
    n = len(data[0][0])
    # each weight row has one extra entry for the bias
    W = [[random.uniform(-1, 1) for _ in range(n + 1)] for _ in range(hidden)]
    V = [random.uniform(-1, 1) for _ in range(hidden + 1)]

    def forward(x):
        h = [sigmoid(sum(w * v for w, v in zip(row, x + [1]))) for row in W]
        return h, sigmoid(sum(w * v for w, v in zip(V, h + [1])))

    for ep in range(1, epochs + 1):
        loss = 0
        for x, y in data:
            h, o = forward(x)
            loss += (y - o) ** 2
            do = (o - y) * o * (1 - o)                                  # output delta
            dh = [do * V[j] * h[j] * (1 - h[j]) for j in range(hidden)]  # hidden deltas
            for j, v in enumerate(h + [1]):
                V[j] -= lr * do * v
            for j in range(hidden):
                for i, v in enumerate(x + [1]):
                    W[j][i] -= lr * dh[j] * v
        if ep % 1000 == 0:
            print(f"epoch {ep:5d}  loss {loss / len(data):.5f}")
    return lambda x: forward(x)[1]


if __name__ == "__main__":
    xor = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]
    predict = train(xor)
    for x, y in xor:
        print(x, "target", y, "predicted", round(predict(x), 3))
