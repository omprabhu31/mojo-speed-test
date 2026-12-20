from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import exp, log, pow, sqrt
from std.memory import Pointer
from std.sys import argv
from std.time import perf_counter_ns

from scalar import Layer, Trainer, write_floats

comptime Floats = Pointer[Float32, MutAnyOrigin]
comptime Integers = Pointer[Int32, MutAnyOrigin]
comptime Buffer = DeviceBuffer[DType.float32]
comptime BLOCK = 128

def index() -> Int:
    return Int(block_idx.x * block_dim.x + thread_idx.x)

def grid(size: Int) -> Int:
    return (size + BLOCK - 1) // BLOCK

def forward(x: Floats, w: Floats, b: Floats, y: Floats,
            raw_batch: Int32, raw_a: Int32, raw_n: Int32, raw_offset: Int32, raw_relu: Int32):
    var batch = Int(raw_batch)
    var a = Int(raw_a)
    var n = Int(raw_n)
    var offset = Int(raw_offset)
    var relu = Int(raw_relu)
    var i = index()
    if i >= batch * n:
        return
    var row = i // n
    var col = i % n
    var acc: Float32 = 0
    for k in range(a):
        acc += x.unsafe_offset(offset + row * a + k)[] * w.unsafe_offset(k * n + col)[]
    var result = acc + b.unsafe_offset(col)[]
    y.unsafe_offset(i).unsafe_write(max(Float32(0), result) if relu != 0 else result)

def loss(logits: Floats, labels: Integers, delta: Floats, values: Floats,
         raw_batch: Int32, raw_n: Int32, raw_cursor: Int32):
    var batch = Int(raw_batch)
    var n = Int(raw_n)
    var cursor = Int(raw_cursor)
    var row = index()
    if row >= batch:
        return
    var start = row * n
    var label = Int(labels.unsafe_offset(cursor + row)[])
    var top = logits.unsafe_offset(start)[]
    var total: Float32 = 0
    for col in range(1, n):
        top = max(top, logits.unsafe_offset(start + col)[])
    for col in range(n):
        var value = exp(logits.unsafe_offset(start + col)[] - top)
        delta.unsafe_offset(start + col).unsafe_write(value)
        total += value
    values.unsafe_offset(row).unsafe_write(log(total) - (logits.unsafe_offset(start + label)[] - top))
    for col in range(n):
        var value = delta.unsafe_offset(start + col)[] / total - Float32(Int(col == label))
        delta.unsafe_offset(start + col).unsafe_write(value / Float32(batch))

def weight_gradient(x: Floats, delta: Floats, dw: Floats, db: Floats,
                    raw_batch: Int32, raw_a: Int32, raw_n: Int32, raw_offset: Int32):
    var batch = Int(raw_batch)
    var a = Int(raw_a)
    var n = Int(raw_n)
    var offset = Int(raw_offset)
    var i = index()
    if i >= a * n:
        return
    var row = i // n
    var col = i % n
    var weight: Float32 = 0
    var bias: Float32 = 0
    for k in range(batch):
        var error = delta.unsafe_offset(k * n + col)[]
        weight += x.unsafe_offset(offset + k * a + row)[] * error
        if row == 0:
            bias += error
    dw.unsafe_offset(i).unsafe_write(weight)
    if row == 0:
        db.unsafe_offset(col).unsafe_write(bias)

def propagate(delta: Floats, w: Floats, x: Floats, previous: Floats, raw_batch: Int32, raw_a: Int32, raw_n: Int32):
    var batch = Int(raw_batch)
    var a = Int(raw_a)
    var n = Int(raw_n)
    var i = index()
    if i >= batch * a:
        return
    var row = i // a
    var col = i % a
    var acc: Float32 = 0
    for k in range(n):
        acc += delta.unsafe_offset(row * n + k)[] * w.unsafe_offset(col * n + k)[]
    previous.unsafe_offset(i).unsafe_write(acc if x.unsafe_offset(i)[] > 0 else 0.0)

def adam(p: Floats, g: Floats, m: Floats, v: Floats, raw_count: Int32, c1: Float32, c2: Float32):
    var count = Int(raw_count)
    var i = index()
    if i >= count:
        return
    var grad = g.unsafe_offset(i)[]
    var first = 0.9 * m.unsafe_offset(i)[] + 0.1 * grad
    var second = 0.999 * v.unsafe_offset(i)[] + 0.001 * (grad * grad)
    m.unsafe_offset(i).unsafe_write(first)
    v.unsafe_offset(i).unsafe_write(second)
    var weight = p.unsafe_offset(i)[] - 0.001 * (first / c1) / (sqrt(second / c2) + 1e-8)
    p.unsafe_offset(i).unsafe_write(weight)

def upload[T: DType](mut destination: DeviceBuffer[T], ref source: List[Scalar[T]]) raises:
    with destination.map_to_host() as mapped:
        for i in range(len(source)):
            mapped[i] = source[i]

def export_buffer(mut file: FileHandle, mut buffer: Buffer, size: Int) raises:
    var values = List[Float32](capacity=size)
    with buffer.map_to_host() as mapped:
        for i in range(size):
            values.append(mapped[i])
    write_floats(file, values)

struct GPULayer(Movable):
    var a: Int
    var n: Int
    var activation: Buffer
    var delta: Buffer
    var w: Buffer
    var b: Buffer
    var dw: Buffer
    var db: Buffer
    var mw: Buffer
    var mb: Buffer
    var vw: Buffer
    var vb: Buffer

    def __init__(out self, ctx: DeviceContext, ref cpu: Layer, batch: Int) raises:
        self.a = cpu.inputs
        self.n = cpu.outputs
        var weights = self.a * self.n
        self.activation = ctx.enqueue_create_buffer[DType.float32](batch * self.n)
        self.delta = ctx.enqueue_create_buffer[DType.float32](batch * self.n)
        self.w = ctx.enqueue_create_buffer[DType.float32](weights)
        self.b = ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dw = ctx.enqueue_create_buffer[DType.float32](weights)
        self.db = ctx.enqueue_create_buffer[DType.float32](self.n)
        self.mw = ctx.enqueue_create_buffer[DType.float32](weights)
        self.mb = ctx.enqueue_create_buffer[DType.float32](self.n)
        self.vw = ctx.enqueue_create_buffer[DType.float32](weights)
        self.vb = ctx.enqueue_create_buffer[DType.float32](self.n)

    def reset(mut self, ref cpu: Layer) raises:
        upload(self.w, cpu.w0)
        upload(self.b, cpu.b0)
        var w = List[Float32](length=self.a * self.n, fill=0.0)
        var b = List[Float32](length=self.n, fill=0.0)
        upload(self.mw, w)
        upload(self.vw, w)
        upload(self.mb, b)
        upload(self.vb, b)

    def forward(ref self, ctx: DeviceContext, ref features: Buffer, batch: Int, offset: Int, relu: Int) raises:
        ctx.enqueue_function[forward](features, self.w, self.b, self.activation, Int32(batch), Int32(self.a),
                                      Int32(self.n), Int32(offset), Int32(relu), grid_dim=grid(batch * self.n), block_dim=BLOCK)

    def backward(ref self, ctx: DeviceContext, ref features: Buffer, batch: Int, offset: Int) raises:
        ctx.enqueue_function[weight_gradient](features, self.delta, self.dw, self.db, Int32(batch),
                                              Int32(self.a), Int32(self.n), Int32(offset),
                                              grid_dim=grid(self.a * self.n), block_dim=BLOCK)

    def propagate(ref self, ctx: DeviceContext, ref previous: GPULayer, batch: Int) raises:
        ctx.enqueue_function[propagate](self.delta, self.w, previous.activation, previous.delta,
                                        Int32(batch), Int32(self.a), Int32(self.n),
                                        grid_dim=grid(batch * self.a), block_dim=BLOCK)

    def update(ref self, ctx: DeviceContext, c1: Float32, c2: Float32) raises:
        var weights = self.a * self.n
        ctx.enqueue_function[adam](self.w, self.dw, self.mw, self.vw, Int32(weights), c1, c2,
                                   grid_dim=grid(weights), block_dim=BLOCK)
        ctx.enqueue_function[adam](self.b, self.db, self.mb, self.vb, Int32(self.n), c1, c2,
                                   grid_dim=grid(self.n), block_dim=BLOCK)

    def export(mut self, mut file: FileHandle) raises:
        var weights = self.a * self.n
        export_buffer(file, self.w, weights)
        export_buffer(file, self.b, self.n)
        export_buffer(file, self.dw, weights)
        export_buffer(file, self.db, self.n)
        export_buffer(file, self.mw, weights)
        export_buffer(file, self.mb, self.n)
        export_buffer(file, self.vw, weights)
        export_buffer(file, self.vb, self.n)

def train(ctx: DeviceContext, ref features: Buffer, ref labels: DeviceBuffer[DType.int32],
          ref losses: Buffer, ref first: GPULayer, ref second: GPULayer, ref third: GPULayer,
          batch: Int, cursor: Int, step: Int) raises:
    var offset = cursor * first.a
    first.forward(ctx, features, batch, offset, 1)
    second.forward(ctx, first.activation, batch, 0, 1)
    third.forward(ctx, second.activation, batch, 0, 0)
    ctx.enqueue_function[loss](third.activation, labels, third.delta, losses, Int32(batch),
                               Int32(third.n), Int32(cursor), grid_dim=grid(batch), block_dim=BLOCK)
    third.backward(ctx, second.activation, batch, 0)
    third.propagate(ctx, second, batch)
    second.backward(ctx, first.activation, batch, 0)
    second.propagate(ctx, first, batch)
    first.backward(ctx, features, batch, offset)
    var c1 = Float32(1 - pow(Float64(0.9), Float64(step)))
    var c2 = Float32(1 - pow(Float64(0.999), Float64(step)))
    first.update(ctx, c1, c2)
    second.update(ctx, c1, c2)
    third.update(ctx, c1, c2)

def main() raises:
    var args = argv()
    if len(args) != 7:
        raise Error("usage: native-gpu ignored fixture batch warmup steps output")
    var batch = atol(args[3])
    var warmup = atol(args[4])
    var steps = atol(args[5])
    if warmup < 0 or steps <= 0:
        raise Error("invalid count")
    var cpu = Trainer(String(args[2]), batch, 1)
    with DeviceContext() as ctx:
        var features = ctx.enqueue_create_buffer[DType.float32](len(cpu.x))
        var labels = ctx.enqueue_create_buffer[DType.int32](len(cpu.labels))
        var losses = ctx.enqueue_create_buffer[DType.float32](batch)
        upload(features, cpu.x)
        upload(labels, cpu.labels)
        var first = GPULayer(ctx, cpu.first, batch)
        var second = GPULayer(ctx, cpu.second, batch)
        var third = GPULayer(ctx, cpu.third, batch)
        first.reset(cpu.first)
        second.reset(cpu.second)
        third.reset(cpu.third)
        for i in range(warmup):
            train(ctx, features, labels, losses, first, second, third, batch, (i * batch) % cpu.rows, i + 1)
        ctx.synchronize()
        first.reset(cpu.first)
        second.reset(cpu.second)
        third.reset(cpu.third)
        ctx.synchronize()
        var start = perf_counter_ns()
        for i in range(steps):
            train(ctx, features, labels, losses, first, second, third, batch, (i * batch) % cpu.rows, i + 1)
        ctx.synchronize()
        var value: Float32 = 0
        with losses.map_to_host() as mapped:
            for i in range(batch):
                value += mapped[i]
        var elapsed = perf_counter_ns() - start
        if args[6] != "-":
            var file = open(String(args[6]), "w")
            first.export(file)
            second.export(file)
            third.export(file)
            file^.close()
        print('{"elapsed_ns":', elapsed, ',"loss":', value / Float32(batch), '}')
