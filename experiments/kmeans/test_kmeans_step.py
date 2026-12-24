"""Check that the Mojo extension matches NumPy and rejects arrays its raw pointers cannot handle."""
import kmeans_step
import numpy as np

from accelerated_driver import numpy_broadcast


def arrays(n=64, d=8, k=5):
    rng = np.random.default_rng(3)
    return dict(points=rng.normal(size=(n, d)), centers=rng.normal(size=(k, d)), sums=np.zeros((k, d)),
                counts=np.zeros(k, dtype=np.int64), labels=np.zeros(n, dtype=np.int32))


def misaligned(array):
    raw = np.zeros(array.nbytes + 1, dtype=np.uint8)
    view = raw[1:].view(array.dtype).reshape(array.shape)
    view[...] = array
    return view


def read_only(array):
    array.flags.writeable = False
    return array


def check(assign):
    actual, expected = arrays(), arrays()
    assign(*actual.values())
    numpy_broadcast(*expected.values())
    for name in actual:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-13, atol=1e-13, err_msg=name)

    rejected = [
        ("points", np.asfortranarray), ("points", lambda a: a.astype(np.float32)),
        ("points", lambda a: a.astype(">f8")), ("points", lambda a: np.repeat(a, 2, axis=1)[:, ::2]),
        ("points", lambda a: a[:, :6].copy()), ("points", lambda a: a[:0]), ("points", lambda a: a[0]),
        ("points", misaligned), ("points", lambda a: a.tolist()),
        ("centers", lambda a: a[:, :4].copy()), ("centers", lambda a: a[:0]), ("centers", np.asfortranarray),
        ("sums", lambda a: a[:-1]), ("sums", read_only), ("sums", lambda a: a.astype(np.float32)),
        ("counts", lambda a: a.astype(np.int32)), ("counts", lambda a: a[:-1]), ("counts", read_only),
        ("labels", lambda a: a[:16]), ("labels", lambda a: a.astype(np.int64)), ("labels", read_only),
    ]
    for number, (name, change) in enumerate(rejected):
        inputs = arrays()
        inputs[name] = change(inputs[name])
        try:
            assign(*inputs.values())
        except Exception:
            continue
        raise AssertionError(f"case {number}: invalid {name} was accepted")
    print(f"{assign.__name__} matches NumPy and rejects {len(rejected)} invalid inputs")


def main():
    check(kmeans_step.assign)
    check(kmeans_step.assign_full_simd)


if __name__ == "__main__":
    main()
