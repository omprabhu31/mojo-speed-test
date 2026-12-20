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

def train[vectorised: Bool](
    ref points: List[Float64], ref initial: List[Float64], n: Int, d: Int, k: Int, iterations: Int
) -> Tuple[Int, List[Float64], List[Int32]]:
    var centers = initial.copy()
    var labels = List[Int32](length=n, fill=0)
    var start = perf_counter_ns()
    for _ in range(iterations):
        var sums = List[Float64](length=k * d, fill=0.0)
        var counts = List[Int](length=k, fill=0)
        var point_data = points.unsafe_ptr()
        var center_data = centers.unsafe_ptr()
        for i in range(n):
            var point = point_data.unsafe_offset(i * d)
            var closest = Float64(1e300)
            var best = 0
            for j in range(k):
                var center = center_data.unsafe_offset(j * d)
                var distance: Float64 = 0
                comptime if vectorised:
                    var lanes = SIMD[DType.float64, 4](0)
                    for dim in range(0, d, 4):
                        var delta = point.unsafe_load[width=4](dim) - center.unsafe_load[width=4](dim)
                        lanes += delta * delta
                    distance = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
                else:
                    for dim in range(d):
                        var delta = point.unsafe_offset(dim)[] - center.unsafe_offset(dim)[]
                        distance += delta * delta
                if distance < closest:
                    best = j
                    closest = distance
            labels[i] = Int32(best)
            counts[best] += 1
            for dim in range(d):
                sums[best * d + dim] += point.unsafe_offset(dim)[]
        for j in range(k):
            var count = counts[j]
            if count > 0:
                for dim in range(d):
                    centers[j * d + dim] = sums[j * d + dim] / Float64(count)
    return (perf_counter_ns() - start, centers^, labels^)

def run[vectorised: Bool](
    ref points: List[Float64], ref initial: List[Float64], n: Int, d: Int, k: Int,
    iterations: Int, warmup: Int, output: String
) raises:
    _ = train[vectorised](points, initial, n, d, k, warmup)
    var result = train[vectorised](points, initial, n, d, k, iterations)
    var file = open(output, "w")
    write_items(file, result[1], 8)
    write_items(file, result[2], 4)
    file^.close()
    print('{"elapsed_ns":', result[0], '}')

def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("usage: kmeans-mojo fixture state iterations warmup scalar|simd")
    var file = open(String(args[1]), "r")
    var shape = read_items[Int32](file, 3, 4)
    var n = Int(shape[0])
    var d = Int(shape[1])
    var k = Int(shape[2])
    if n <= 0 or d <= 0 or k <= 0 or d % 4 != 0:
        raise Error("invalid k-means fixture")
    var points = read_items[Float64](file, n * d, 8)
    var initial = read_items[Float64](file, k * d, 8)
    var iterations = atol(args[3])
    var warmup = atol(args[4])
    if iterations < 1 or warmup < 0:
        raise Error("invalid iteration count")
    var output = String(args[2])
    if args[5] == "scalar":
        run[False](points, initial, n, d, k, iterations, warmup, output)
    elif args[5] == "simd":
        run[True](points, initial, n, d, k, iterations, warmup, output)
    else:
        raise Error("unknown distance mode")
