"""Independent float64 training and inference reference."""
import numpy as np


class Reference:
    def __init__(self, parameters):
        self.parameters = [value.astype(np.float64, copy=True) for value in parameters]
        self.m = [np.zeros_like(value) for value in self.parameters]
        self.v = [np.zeros_like(value) for value in self.parameters]
        self.iteration = 0

    def forward(self, features):
        w1, b1, w2, b2, w3, b3 = self.parameters
        x = features.astype(np.float64, copy=False)
        h1 = np.maximum(x @ w1 + b1, 0)
        h2 = np.maximum(h1 @ w2 + b2, 0)
        return h1, h2, h2 @ w3 + b3

    def gradients(self, features, labels):
        h1, h2, logits = self.forward(features)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        normaliser = exp.sum(axis=1, keepdims=True)
        rows = np.arange(len(labels))
        loss = np.mean(np.log(normaliser[:, 0]) - shifted[rows, labels])
        dz3 = exp / normaliser
        dz3[rows, labels] -= 1
        dz3 /= len(labels)
        dz2 = (dz3 @ self.parameters[4].T) * (h2 > 0)
        dz1 = (dz2 @ self.parameters[2].T) * (h1 > 0)
        grad = [features.T @ dz1, dz1.sum(axis=0), h1.T @ dz2, dz2.sum(axis=0),
                h2.T @ dz3, dz3.sum(axis=0)]
        return float(loss), grad

    def step(self, features, labels):
        loss, gradients = self.gradients(features, labels)
        self.apply_gradients(gradients)
        return loss

    def apply_gradients(self, gradients):
        self.iteration += 1
        for p, m, v, grad in zip(self.parameters, self.m, self.v, gradients, strict=True):
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad**2
            m_hat = m / (1 - 0.9**self.iteration)
            v_hat = v / (1 - 0.999**self.iteration)
            p -= 0.001 * m_hat / (np.sqrt(v_hat) + 1e-8)

    def evaluate(self, features, labels):
        logits = self.forward(features)[2]
        shifted = logits - logits.max(axis=1, keepdims=True)
        losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]
        return {"validation_loss": float(losses.mean()),
                "validation_accuracy": float(np.mean(logits.argmax(axis=1) == labels))}
