"""A small neural network with its training, only with numpy."""

import numpy as np

SIZES = 256, 256, 128


class Net:
    def __init__(self, inputs, outputs, random, last=0.01):
        sizes, self.p = (inputs, *SIZES, outputs), []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            q = np.linalg.qr(random.normal(size=(max(a, b), min(a, b))))[0]
            w = q if a >= b else q.T
            self.p += [(w * (last if i == len(sizes) - 2 else 1.2)).astype(np.float32), np.zeros(b, np.float32)]
        self.moments = None

    def __call__(self, x):
        return self.forward(x)[-1]

    def forward(self, x):
        out, n = [x], len(self.p) // 2
        for i in range(n):
            x = x @ self.p[2 * i] + self.p[2 * i + 1]
            if i < n - 1:
                x = np.tanh(x)
            out.append(x)
        return out

    def backward(self, out, g):
        """gradients of all weights, if `g` is the one of the output"""
        grads, n = [None] * len(self.p), len(self.p) // 2
        for i in reversed(range(n)):
            if i < n - 1:
                g = g * (1 - out[i + 1] ** 2)
            grads[2 * i], grads[2 * i + 1] = out[i].T @ g, g.sum(0)
            g = g @ self.p[2 * i].T
        return grads

    def learn(self, grads, rate, longest=1.0):
        self.moments = adam(self.p, grads, self.moments, rate, longest)


def adam(p, grads, moments, rate, longest):
    """one step of Adam, for gradients that are not longer than `longest`"""
    if moments is None:
        moments = [0, [np.zeros_like(x) for x in p], [np.zeros_like(x) for x in p]]
    size = np.sqrt(sum(float((g * g).sum()) for g in grads))
    shorter = min(1.0, longest / (size + 1e-9))
    moments[0] += 1
    k = moments[0]
    for x, g, a, b in zip(p, grads, moments[1], moments[2]):
        g = g * shorter
        a += 0.1 * (g - a)
        b += 0.001 * (g * g - b)
        x -= rate * (a / (1 - 0.9**k)) / (np.sqrt(b / (1 - 0.999**k)) + 1e-8)
    return moments


class Policy:
    """What the robot uses in the end: the scaling of the inputs and one network"""

    def __init__(self, middle, size, net):
        self.middle, self.size, self.net = middle, size, net

    def scale(self, x):
        """a network without the camera only gets the first inputs"""
        return np.clip((x[..., : len(self.middle)] - self.middle) / self.size, -5, 5).astype(np.float32)

    def __call__(self, x):
        return self.net(self.scale(x))

    def save(self, file, **more):
        weights = {f"p{i}": x for i, x in enumerate(self.net.p)}
        np.savez(file, middle=self.middle, size=self.size, **weights, **more)

    @staticmethod
    def load(file):
        z = np.load(file)
        net = Net.__new__(Net)
        net.p, net.moments = [z[f"p{i}"] for i in range(sum(k[1:].isdigit() and k[0] == "p" for k in z.files))], None
        return Policy(z["middle"], z["size"], net)
