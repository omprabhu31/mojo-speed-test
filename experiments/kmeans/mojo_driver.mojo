from kernels import add_point, squared_distance
from std.sys import argv
from std.time import perf_counter_ns

def read_items[T: TrivialRegisterPassable](ref file: FileHandle, count: Int, width: Int) raises -> List[T]:
    var bytes = file.read_bytes(count * width)
    if len(bytes) != count * width:
        raise Error("truncated k-means fixture")
    var source = bytes.unsafe_ptr().unsafe_bitcast[T]()
    var values = List[T](capacity=count)
    for i in range(count):
        values.append(source.unsafe_offset(i)[])
    return values^

def write_items[T: TrivialRegisterPassable](mut file: FileHandle, ref values: List[T], width: Int) raises:
    var bytes = Span(unsafe_ptr=values.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(values) * width)
    file.write_all(bytes)

def train[width: Int, totals_width: Int](
    ref points: List[Float64], ref initial: List[Float64], n: Int, d: Int, k: Int, iterations: Int
) -> Tuple[Int, List[Float64], List[Int32]]:
    var centers = initial.copy()
    var labels = List[Int32](length=n, fill=0)
    var start = perf_counter_ns()
    for _ in range(iterations):
        var sums = List[Float64](length=k * d, fill=0.0)
        var counts = List[Int](length=k, fill=0)
        var sum_data = sums.unsafe_ptr()
        var point_data = points.unsafe_ptr().as_imm()
        var center_data = centers.unsafe_ptr().as_imm()
        for i in range(n):
            var point = point_data.unsafe_offset(i * d)
            var closest = Float64(1e300)
            var best = 0
            for j in range(k):
                var distance = squared_distance[width](point, center_data.unsafe_offset(j * d), d)
                if distance < closest:
                    best = j
                    closest = distance
            labels[i] = Int32(best)
            counts[best] += 1
            add_point[totals_width](sum_data.unsafe_offset(best * d), point, d)
        for j in range(k):
            var count = counts[j]
            if count > 0:
                for dim in range(d):
                    centers[j * d + dim] = sums[j * d + dim] / Float64(count)
    return (perf_counter_ns() - start, centers^, labels^)

def run[width: Int, totals_width: Int](
    ref points: List[Float64], ref initial: List[Float64], n: Int, d: Int, k: Int,
    iterations: Int, warmup: Int, output: String
) raises:
    if d % width != 0 or d % totals_width != 0:
        raise Error("the feature count must be a multiple of the SIMD width")
    _ = train[width, totals_width](points, initial, n, d, k, warmup)
    var result = train[width, totals_width](points, initial, n, d, k, iterations)
    var file = open(output, "w")
    write_items(file, result[1], 8)
    write_items(file, result[2], 4)
    file^.close()
    print('{"elapsed_ns":', result[0], '}')

def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("usage: kmeans-mojo fixture state iterations warmup scalar|simd|simd8|simd16|simd-full")
    var file = open(String(args[1]), "r")
    var shape = read_items[Int32](file, 3, 4)
    var n = Int(shape[0])
    var d = Int(shape[1])
    var k = Int(shape[2])
    if n <= 0 or d <= 0 or k <= 0:
        raise Error("invalid k-means fixture")
    var points = read_items[Float64](file, n * d, 8)
    var initial = read_items[Float64](file, k * d, 8)
    var iterations = atol(args[3])
    var warmup = atol(args[4])
    if iterations < 1 or warmup < 0:
        raise Error("invalid iteration count")
    var output = String(args[2])
    if args[5] == "scalar":
        run[1, 1](points, initial, n, d, k, iterations, warmup, output)
    elif args[5] == "simd":
        run[4, 1](points, initial, n, d, k, iterations, warmup, output)
    elif args[5] == "simd8":
        run[8, 1](points, initial, n, d, k, iterations, warmup, output)
    elif args[5] == "simd16":
        run[16, 1](points, initial, n, d, k, iterations, warmup, output)
    elif args[5] == "simd-full":
        run[4, 4](points, initial, n, d, k, iterations, warmup, output)
    else:
        raise Error("unknown distance mode")
