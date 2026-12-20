"""Drive the shared training kernels from Python without batching ABI calls."""
import ctypes as c
import json
import os
import sys


def run(library, fixture, batch, warmup, steps, output, mode="train"):
    lib = c.CDLL(library)
    lib.study_open.argtypes = [c.c_char_p, c.c_int]
    lib.study_open.restype = c.c_void_p
    lib.study_export.argtypes = [c.c_void_p, c.c_char_p]
    lib.study_export.restype = c.c_int
    lib.study_export_logits.argtypes = [c.c_void_p, c.c_char_p]
    lib.study_export_logits.restype = c.c_int
    for function in (lib.study_close, lib.study_reset, lib.study_forward, lib.study_backward,
                     lib.study_update, lib.study_inference):
        function.argtypes = [c.c_void_p]
        function.restype = None
    lib.study_loss.argtypes = [c.c_void_p]
    lib.study_loss.restype = None
    lib.study_finish.argtypes = [c.c_void_p]
    lib.study_finish.restype = c.c_float
    lib.study_now_ns.restype = c.c_uint64
    lib.study_library_path.restype = c.c_char_p
    state = lib.study_open(os.fsencode(fixture), batch)
    if not state:
        raise ValueError("invalid fixture or batch")
    try:
        reset, forward, loss, backward, update = (
            lib.study_reset, lib.study_forward, lib.study_loss, lib.study_backward, lib.study_update)
        predict = lib.study_inference
        pretrain = 20 if mode == "inference" else warmup
        for _ in range(pretrain):
            forward(state)
            loss(state)
            backward(state)
            update(state)
        if mode == "inference":
            for _ in range(warmup):
                predict(state)
            lib.study_finish(state)
        else:
            reset(state)
        start = lib.study_now_ns()
        if mode == "inference":
            for _ in range(steps):
                predict(state)
        else:
            for _ in range(steps):
                forward(state)
                loss(state)
                backward(state)
                update(state)
        value = lib.study_finish(state)
        elapsed = lib.study_now_ns() - start
        export = lib.study_export_logits if mode == "inference" else lib.study_export
        if output != "-" and not export(state, os.fsencode(output)):
            raise OSError("could not export state")
        return {"elapsed_ns": elapsed, "loss": value, "loaded_library": os.fsdecode(lib.study_library_path())}
    finally:
        lib.study_close(state)


if __name__ == "__main__":
    library, fixture, batch, warmup, steps, output, *mode = sys.argv[1:]
    print(json.dumps(run(library, fixture, int(batch), int(warmup), int(steps), output, *mode), allow_nan=False))
