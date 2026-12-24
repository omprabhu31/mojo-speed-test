"""Python extension holding the k-means assignment step from the native Mojo SIMD driver."""
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

def checked_address(
    array: PythonObject, name: String, typestr: String, rows: Int, columns: Int, writable: Bool
) raises -> Int:
    """Return the data address of an array after checking everything the raw pointers rely on.

    `columns` is zero for a one-dimensional array.
    """
    # One attribute lookup describes the whole buffer. Strides are None only when C-contiguous.
    var interface = array.__array_interface__
    var shape = interface["shape"]
    var expected_rank = 2 if columns else 1
    if len(shape) != expected_rank or Int(py=shape[0]) != rows or (columns and Int(py=shape[1]) != columns):
        raise Error(name, " has the wrong shape")
    if String(py=interface["typestr"]) != typestr:
        raise Error(name, " must have dtype ", typestr)
    if interface["strides"] is not Python.none():
        raise Error(name, " must be C-contiguous")
    var data = interface["data"]
    if writable and Bool(py=data[1]):
        raise Error(name, " must be writable")
    var address = Int(py=data[0])
    if address % 8 != 0 and not (typestr == "<i4" and address % 4 == 0):
        raise Error(name, " must be aligned")
    return address

def assign(
    points: PythonObject, centers: PythonObject, sums: PythonObject, counts: PythonObject,
    labels: PythonObject
) raises -> PythonObject:
    """Label each point and accumulate cluster sums into the caller's NumPy arrays.

    Every array is checked on every call, because the loop below reads and writes raw memory.
    """
    var n = len(points)
    var k = len(centers)
    var d = Int(py=points.shape[1]) if n else 0
    if n == 0 or k == 0 or d == 0 or d % 4 != 0:
        raise Error("expected points, centers and a feature count that is a multiple of four")
    # NumPy owns these buffers and the Python caller keeps them alive for the whole call.
    var point_data = ImmPointer[Float64, ImmUntrackedOrigin](
        unsafe_from_address=checked_address(points, "points", "<f8", n, d, False))
    var center_data = ImmPointer[Float64, ImmUntrackedOrigin](
        unsafe_from_address=checked_address(centers, "centers", "<f8", k, d, False))
    var sum_data = MutPointer[Float64, MutUntrackedOrigin](
        unsafe_from_address=checked_address(sums, "sums", "<f8", k, d, True))
    var count_data = MutPointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=checked_address(counts, "counts", "<i8", k, 0, True))
    var label_data = MutPointer[Int32, MutUntrackedOrigin](
        unsafe_from_address=checked_address(labels, "labels", "<i4", n, 0, True))
    for i in range(n):
        var point = point_data.unsafe_offset(i * d)
        var closest = Float64(1e300)
        var best = 0
        for j in range(k):
            var center = center_data.unsafe_offset(j * d)
            var lanes = SIMD[.float64, 4](0)
            for dim in range(0, d, 4):
                var delta = point.unsafe_load[width=4](dim) - center.unsafe_load[width=4](dim)
                lanes += delta * delta
            var distance = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
            if distance < closest:
                best = j
                closest = distance
        label_data.unsafe_offset(i)[] = Int32(best)
        count_data.unsafe_offset(best)[] += 1
        var total = sum_data.unsafe_offset(best * d)
        for dim in range(d):
            total.unsafe_offset(dim)[] += point.unsafe_offset(dim)[]
    return Python.none()

@export
def PyInit_kmeans_step() abi("C") -> PythonObject:
    try:
        var module = PythonModuleBuilder("kmeans_step")
        module.def_function[assign]("assign")
        return module.finalize()
    except error:
        abort(String("failed to create kmeans_step: ", error))
