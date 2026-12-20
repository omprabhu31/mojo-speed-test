from std.memory import Pointer
from max.gpu import thread_idx
from max.gpu.host import DeviceContext

def write_result(result: Pointer[Float32, MutAnyOrigin]):
    result.unsafe_offset(Int(thread_idx.x)).unsafe_write(Float32(thread_idx.x + 1))

def main() raises:
    with DeviceContext() as ctx:
        var output = ctx.enqueue_create_buffer[DType.float32](4)
        ctx.enqueue_function[write_result](output, grid_dim=1, block_dim=4)
        ctx.synchronize()
        with output.map_to_host() as mapped:
            for i in range(4):
                if mapped[i] != Float32(i + 1):
                    raise Error("GPU probe returned incorrect data")
        print("GPU probe passed on", ctx.device().get_name())
