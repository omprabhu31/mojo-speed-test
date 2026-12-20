from max.algorithm import parallelize
from std.math import exp, log, sqrt, pow
from std.sys import argv
from std.time import perf_counter_ns

def read_items[T: TrivialRegisterPassable](ref file: FileHandle, count: Int) raises -> List[T]:
    var bytes = file.read_bytes(count * 4)
    if len(bytes) != count * 4:
        raise Error("truncated fixture")
    var source = bytes.unsafe_ptr().unsafe_bitcast[T]()
    var result = List[T](capacity=count)
    for i in range(count):
        result.append(source.unsafe_offset(i)[])
    return result^

def write_floats(mut file: FileHandle, ref values: List[Float32]) raises:
    var bytes = Span(unsafe_ptr=values.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(values) * 4)
    file.write_all(bytes)

def zeros(count: Int) -> List[Float32]:
    return List[Float32](length=count, fill=0.0)

struct Layer(Movable):
    var inputs: Int
    var outputs: Int
    var w0: List[Float32]
    var b0: List[Float32]
    var w: List[Float32]
    var b: List[Float32]
    var dw: List[Float32]
    var db: List[Float32]
    var mw: List[Float32]
    var mb: List[Float32]
    var vw: List[Float32]
    var vb: List[Float32]
    var activation: List[Float32]
    var delta: List[Float32]

    def __init__(out self, ref file: FileHandle, inputs: Int, outputs: Int, batch: Int) raises:
        self.inputs = inputs
        self.outputs = outputs
        self.w0 = read_items[Float32](file, inputs * outputs)
        self.b0 = read_items[Float32](file, outputs)
        self.w = self.w0.copy()
        self.b = self.b0.copy()
        self.dw = zeros(len(self.w))
        self.db = zeros(len(self.b))
        self.mw = zeros(len(self.w))
        self.mb = zeros(len(self.b))
        self.vw = zeros(len(self.w))
        self.vb = zeros(len(self.b))
        self.activation = zeros(batch * outputs)
        self.delta = zeros(batch * outputs)

    def reset(mut self):
        self.w = self.w0.copy()
        self.b = self.b0.copy()
        self.mw = zeros(len(self.w))
        self.mb = zeros(len(self.b))
        self.vw = zeros(len(self.w))
        self.vb = zeros(len(self.b))

    def forward(mut self, ref x: List[Float32], offset: Int, batch: Int, relu: Bool, workers: Int):
        var a = self.inputs
        var b = self.outputs
        var weights = self.w.unsafe_ptr()
        var bias = self.b.unsafe_ptr()
        var activation = self.activation.unsafe_ptr()
        var features = x.unsafe_ptr()
        var chunks = min(workers, batch)

        def work(chunk: Int) {imm a, b, weights, bias, activation, features, offset, batch, chunks, relu}:
            for row in range(chunk * batch // chunks, (chunk + 1) * batch // chunks):
                for col in range(b):
                    var sum: Float32 = 0
                    for k in range(a):
                        sum += features.unsafe_offset(offset + row * a + k)[] * weights.unsafe_offset(k * b + col)[]
                    var value = sum + bias.unsafe_offset(col)[]
                    activation.unsafe_offset(row * b + col).unsafe_write(max(Float32(0), value) if relu else value)

        if chunks == 1:
            work(0)
        else:
            parallelize(work, chunks)

    def backward(mut self, ref x: List[Float32], offset: Int, batch: Int, workers: Int):
        var a = self.inputs
        var b = self.outputs
        var features = x.unsafe_ptr()
        var delta = self.delta.unsafe_ptr()
        var weight_gradients = self.dw.unsafe_ptr()
        var chunks = min(workers, a)

        def work(chunk: Int) {imm a, b, features, delta, weight_gradients, offset, batch, chunks}:
            for row in range(chunk * a // chunks, (chunk + 1) * a // chunks):
                for col in range(b):
                    var sum: Float32 = 0
                    for k in range(batch):
                        sum += features.unsafe_offset(offset + k * a + row)[] * delta.unsafe_offset(k * b + col)[]
                    weight_gradients.unsafe_offset(row * b + col).unsafe_write(sum)

        if chunks == 1:
            work(0)
        else:
            parallelize(work, chunks)
        for col in range(b):
            var sum: Float32 = 0
            for row in range(batch):
                sum += self.delta[row * b + col]
            self.db[col] = sum

    def propagate(ref self, mut previous: Layer, batch: Int, workers: Int):
        var a = self.inputs
        var b = self.outputs
        var weights = self.w.unsafe_ptr()
        var delta = self.delta.unsafe_ptr()
        var activation = previous.activation.unsafe_ptr()
        var destination = previous.delta.unsafe_ptr()
        var chunks = min(workers, batch)

        def work(chunk: Int) {imm a, b, weights, delta, activation, destination, batch, chunks}:
            for row in range(chunk * batch // chunks, (chunk + 1) * batch // chunks):
                for col in range(a):
                    var sum: Float32 = 0
                    for k in range(b):
                        sum += delta.unsafe_offset(row * b + k)[] * weights.unsafe_offset(col * b + k)[]
                    var pos = row * a + col
                    destination.unsafe_offset(pos).unsafe_write(sum if activation.unsafe_offset(pos)[] > 0 else 0.0)

        if chunks == 1:
            work(0)
        else:
            parallelize(work, chunks)

    def loss(mut self, ref labels: List[Int32], cursor: Int, batch: Int) -> Float32:
        var result: Float32 = 0
        for row in range(batch):
            var start = row * self.outputs
            var label = Int(labels[cursor + row])
            var top = self.activation[start]
            for c in range(1, self.outputs):
                top = max(top, self.activation[start + c])
            var total: Float32 = 0
            for c in range(self.outputs):
                var i = start + c
                self.delta[i] = exp(self.activation[i] - top)
                total += self.delta[i]
            result += log(total) - (self.activation[start + label] - top)
            for c in range(self.outputs):
                var i = start + c
                self.delta[i] = (self.delta[i] / total - Float32(Int(c == label))) / Float32(batch)
        return result / Float32(batch)

    def update(mut self, c1: Float32, c2: Float32):
        adam(self.w, self.dw, self.mw, self.vw, c1, c2)
        adam(self.b, self.db, self.mb, self.vb, c1, c2)

    def export(ref self, mut file: FileHandle) raises:
        write_floats(file, self.w)
        write_floats(file, self.b)
        write_floats(file, self.dw)
        write_floats(file, self.db)
        write_floats(file, self.mw)
        write_floats(file, self.mb)
        write_floats(file, self.vw)
        write_floats(file, self.vb)

def adam(mut p: List[Float32], ref g: List[Float32],
         mut m: List[Float32], mut v: List[Float32], c1: Float32, c2: Float32):
    for i in range(len(p)):
        m[i] = 0.9 * m[i] + 0.1 * g[i]
        v[i] = 0.999 * v[i] + 0.001 * (g[i] * g[i])
        p[i] -= 0.001 * (m[i] / c1) / (sqrt(v[i] / c2) + 1e-8)

struct Trainer(Movable):
    var rows: Int
    var batch: Int
    var workers: Int
    var cursor: Int
    var step: Int
    var x: List[Float32]
    var labels: List[Int32]
    var first: Layer
    var second: Layer
    var third: Layer

    def __init__(out self, path: String, batch: Int, workers: Int) raises:
        var file = open(path, "r")
        var shape = read_items[Int32](file, 6)
        for dimension in shape:
            if dimension <= 0 or dimension > 65536:
                raise Error("invalid fixture dimensions")
        self.rows = Int(shape[0])
        if batch <= 0 or self.rows % batch != 0:
            raise Error("batch does not divide the fixture")
        self.batch = batch
        self.workers = workers
        self.cursor = 0
        self.step = 0
        self.x = read_items[Float32](file, self.rows * Int(shape[1]))
        self.labels = read_items[Int32](file, self.rows)
        for label in self.labels:
            if label < 0 or label >= shape[4]:
                raise Error("label outside class range")
        self.first = Layer(file, Int(shape[1]), Int(shape[2]), batch)
        self.second = Layer(file, Int(shape[2]), Int(shape[3]), batch)
        self.third = Layer(file, Int(shape[3]), Int(shape[4]), batch)

    def reset(mut self):
        self.cursor = 0
        self.step = 0
        self.first.reset()
        self.second.reset()
        self.third.reset()

    def train(mut self) -> Float32:
        var offset = self.cursor * self.first.inputs
        self.first.forward(self.x, offset, self.batch, True, self.workers)
        self.second.forward(self.first.activation, 0, self.batch, True, self.workers)
        self.third.forward(self.second.activation, 0, self.batch, False, self.workers)
        var loss = self.third.loss(self.labels, self.cursor, self.batch)
        self.third.backward(self.second.activation, 0, self.batch, self.workers)
        self.third.propagate(self.second, self.batch, self.workers)
        self.second.backward(self.first.activation, 0, self.batch, self.workers)
        self.second.propagate(self.first, self.batch, self.workers)
        self.first.backward(self.x, offset, self.batch, self.workers)
        self.step += 1
        var c1 = Float32(1 - pow(Float64(0.9), Float64(self.step)))
        var c2 = Float32(1 - pow(Float64(0.999), Float64(self.step)))
        self.first.update(c1, c2)
        self.second.update(c1, c2)
        self.third.update(c1, c2)
        self.cursor = (self.cursor + self.batch) % self.rows
        return loss

    def export(ref self, path: String) raises:
        var file = open(path, "w")
        self.first.export(file)
        self.second.export(file)
        self.third.export(file)
        file^.close()

def main() raises:
    var args = argv()
    if len(args) != 7:
        raise Error("usage: scalar-mojo workers fixture batch warmup steps output")
    var workers = atol(args[1])
    var batch = atol(args[3])
    var warmup = atol(args[4])
    var steps = atol(args[5])
    if workers <= 0 or warmup < 0 or steps <= 0:
        raise Error("invalid count")
    var model = Trainer(String(args[2]), batch, workers)
    for _ in range(warmup):
        _ = model.train()
    model.reset()
    var start = perf_counter_ns()
    var value: Float32 = 0
    for _ in range(steps):
        value = model.train()
    var elapsed = perf_counter_ns() - start
    if args[6] != "-":
        model.export(String(args[6]))
    print('{"elapsed_ns":', elapsed, ',"loss":', value, '}')
