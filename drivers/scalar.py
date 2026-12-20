"""Explicit single-worker Python FP32 driver."""
from array import array
from math import exp, log, sqrt
import json
import struct
import sys
from time import perf_counter_ns

FLOAT = struct.Struct("<f")


def f32(value):
    return FLOAT.unpack(FLOAT.pack(value))[0]


def zeros(n):
    return [0.0] * n


class Layer:
    def __init__(self, inputs, outputs, batch, source):
        self.inputs, self.outputs = inputs, outputs
        self.w0 = list(source(inputs * outputs))
        self.b0 = list(source(outputs))
        self.activation = zeros(batch * outputs)
        self.delta = zeros(batch * outputs)
        self.reset()

    def reset(self):
        self.w, self.b = self.w0.copy(), self.b0.copy()
        self.dw, self.db = zeros(len(self.w)), zeros(len(self.b))
        self.mw, self.mb = zeros(len(self.w)), zeros(len(self.b))
        self.vw, self.vb = zeros(len(self.w)), zeros(len(self.b))


class Trainer:
    def __init__(self, fixture, batch):
        self.batch = batch
        with open(fixture, "rb") as stream:
            self.rows, inputs, first, second, classes, _ = struct.unpack("<6i", stream.read(24))
            if batch <= 0 or self.rows % batch:
                raise ValueError("batch must divide the fixture")
            def read(kind, count):
                values = array(kind)
                values.fromfile(stream, count)
                if sys.byteorder != "little":
                    values.byteswap()
                return values

            self.x = list(read("f", self.rows * inputs))
            self.labels = list(read("i", self.rows))
            self.layers = [Layer(a, b, batch, lambda n: read("f", n))
                           for a, b in zip((inputs, first, second), (first, second, classes), strict=True)]
        self.reset()

    def reset(self):
        self.cursor = 0
        self.iteration = 0
        for layer in self.layers:
            layer.reset()

    def forward(self):
        x = self.x
        offset = self.cursor * self.layers[0].inputs
        for index, layer in enumerate(self.layers):
            a, b = layer.inputs, layer.outputs
            for row in range(self.batch):
                for col in range(b):
                    total = 0.0
                    for k in range(a):
                        total = f32(total + f32(x[offset + row * a + k] * layer.w[k * b + col]))
                    value = f32(total + layer.b[col])
                    layer.activation[row * b + col] = max(value, 0.0) if index < 2 else value
            x, offset = layer.activation, 0

    def loss(self):
        l = self.layers[-1]
        total_loss = 0.0
        for row in range(self.batch):
            start = row * l.outputs
            label = self.labels[self.cursor + row]
            top = max(l.activation[start:start + l.outputs])
            total = 0.0
            for col in range(l.outputs):
                i = start + col
                l.delta[i] = f32(exp(f32(l.activation[i] - top)))
                total = f32(total + l.delta[i])
            total_loss = f32(total_loss + f32(f32(log(total)) - f32(l.activation[start + label] - top)))
            for col in range(l.outputs):
                i = start + col
                l.delta[i] = f32(f32(f32(l.delta[i] / total) - int(col == label)) / self.batch)
        return f32(total_loss / self.batch)

    def backward(self):
        for i in range(2, -1, -1):
            l = self.layers[i]
            previous = self.layers[i - 1] if i else None
            x = previous.activation if previous else self.x
            a, b = l.inputs, l.outputs
            offset = 0 if previous else self.cursor * a
            for row in range(a):
                for col in range(b):
                    total = 0.0
                    for k in range(self.batch):
                        total = f32(total + f32(x[offset + k * a + row] * l.delta[k * b + col]))
                    l.dw[row * b + col] = total
            for col in range(b):
                total = 0.0
                for row in range(self.batch):
                    total = f32(total + l.delta[row * b + col])
                l.db[col] = total
            if previous:
                for row in range(self.batch):
                    for col in range(a):
                        total = 0.0
                        for k in range(b):
                            total = f32(total + f32(l.delta[row * b + k] * l.w[col * b + k]))
                        previous.delta[row * a + col] = total if x[row * a + col] > 0 else 0.0

    def update(self):
        self.iteration += 1
        c1, c2 = f32(1 - 0.9**self.iteration), f32(1 - 0.999**self.iteration)
        beta1, beta2 = f32(0.9), f32(0.999)
        alpha1, alpha2 = f32(0.1), f32(0.001)
        epsilon = f32(1e-8)
        for l in self.layers:
            for p, g, m, v in ((l.w, l.dw, l.mw, l.vw), (l.b, l.db, l.mb, l.vb)):
                for i, value in enumerate(g):
                    m[i] = f32(f32(beta1 * m[i]) + f32(alpha1 * value))
                    v[i] = f32(f32(beta2 * v[i]) + f32(alpha2 * f32(value * value)))
                    denominator = f32(f32(sqrt(f32(v[i] / c2))) + epsilon)
                    p[i] = f32(p[i] - f32(f32(alpha2 * f32(m[i] / c1)) / denominator))
        self.cursor = (self.cursor + self.batch) % self.rows

    def step(self):
        self.forward()
        loss = self.loss()
        self.backward()
        self.update()
        return loss

    def export(self, path):
        with open(path, "wb") as stream:
            for l in self.layers:
                for values in (l.w, l.b, l.dw, l.db, l.mw, l.mb, l.vw, l.vb):
                    data = array("f", values)
                    if sys.byteorder != "little":
                        data.byteswap()
                    data.tofile(stream)


if __name__ == "__main__":
    _, fixture, batch, warmup, steps, output = sys.argv[1:]
    model = Trainer(fixture, int(batch))
    for _ in range(int(warmup)):
        model.step()
    model.reset()
    start = perf_counter_ns()
    for _ in range(int(steps)):
        value = model.step()
    elapsed = perf_counter_ns() - start
    if output != "-":
        model.export(output)
    print(json.dumps({"elapsed_ns": elapsed, "loss": value}, allow_nan=False))
