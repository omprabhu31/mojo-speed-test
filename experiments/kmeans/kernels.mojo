"""Inner loops shared by the native Mojo driver and the Python extension.

A width of one is the plain scalar loop. The caller checks that `d` is a multiple of the width.
"""

def reduce_lanes[width: Int](lanes: SIMD[.float64, width]) -> Float64:
    """Add the halves together until four lanes remain, then add those in pairs."""
    comptime if width == 1:
        return lanes[0]
    elif width == 4:
        return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    else:
        comptime half = width // 2
        return reduce_lanes(lanes.slice[half]() + lanes.slice[half, offset=half]())

@inline(.always)
def squared_distance[width: Int](point: ImmPointer[Float64, _], center: ImmPointer[Float64, _], d: Int) -> Float64:
    """Keep `width` running totals and combine them at the end."""
    var lanes = SIMD[.float64, width](0)
    for dim in range(0, d, width):
        var delta = point.unsafe_load[width=width](dim) - center.unsafe_load[width=width](dim)
        lanes += delta * delta
    return reduce_lanes(lanes)

@inline(.always)
def add_point[width: Int](total: MutPointer[Float64, _], point: ImmPointer[Float64, _], d: Int):
    """Add a point to its cluster total, `width` features at a time."""
    for dim in range(0, d, width):
        total.unsafe_store(dim, total.unsafe_load[width=width](dim) + point.unsafe_load[width=width](dim))
