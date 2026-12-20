from std.ffi import CStringSpan, OwnedDLHandle, c_float, c_int
from std.memory import MutOpaquePointer
from std.sys import argv

comptime Handle = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

def main() raises:
    var args = argv()
    if len(args) != 7 and len(args) != 8:
        raise Error("usage: shared-mojo library fixture batch warmup steps output")
    var lib = OwnedDLHandle(String(args[1]))
    var fixture = String(args[2])
    var batch = atol(args[3])
    var warmup = atol(args[4])
    var steps = atol(args[5])
    var output = String(args[6])
    var predict = len(args) == 8 and args[7] == "inference"
    if batch <= 0 or warmup < 0 or steps <= 0:
        raise Error("invalid count")
    var load = lib.get_function[Handle]("study_open")
    var close = lib.get_function("study_close")
    var inference = lib.get_function("study_inference")
    var export_logits = lib.get_function[c_int]("study_export_logits")
    var reset = lib.get_function("study_reset")
    var forward = lib.get_function("study_forward")
    var loss = lib.get_function("study_loss")
    var finish = lib.get_function[c_float]("study_finish")
    var now = lib.get_function[UInt64]("study_now_ns")
    var library_path = lib.get_function[CStringSpan[ImmUnsafeUntrackedOrigin]]("study_library_path")
    var backward = lib.get_function("study_backward")
    var update = lib.get_function("study_update")
    var export = lib.get_function[c_int]("study_export")
    var state = load(fixture.as_c_string_span(), c_int(batch))
    if not state:
        raise Error("invalid fixture or batch")
    var pretrain = 20 if predict else warmup
    for _ in range(pretrain):
        forward(state)
        loss(state)
        backward(state)
        update(state)
    if predict:
        for _ in range(warmup):
            inference(state)
        _ = finish(state)
    else:
        reset(state)
    var start = now()
    if predict:
        for _ in range(steps):
            inference(state)
    else:
        for _ in range(steps):
            forward(state)
            loss(state)
            backward(state)
            update(state)
    var value = finish(state)
    var elapsed = now() - start
    if output != "-":
        var path = output.as_c_string_span()
        var success = export_logits(state, path) if predict else export(state, path)
        if success != 1:
            close(state)
            raise Error("could not export state")
    close(state)
    print(String(library_path()))
    print('{"elapsed_ns":', elapsed, ',"loss":', value, '}')
