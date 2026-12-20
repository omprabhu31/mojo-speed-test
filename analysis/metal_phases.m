#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    uint32_t batch, width_in, width_out, offset, relu;
} Shape;

static uint64_t now_ns(void) {
    struct timespec timestamp;
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return (uint64_t)timestamp.tv_sec * UINT64_C(1000000000) + timestamp.tv_nsec;
}

static void fill(id<MTLBuffer> buffer, float value) {
    float *data = buffer.contents;
    for (NSUInteger i = 0; i < buffer.length / sizeof(float); ++i) data[i] = value;
}

static void report(id<MTLCommandBuffer> command, const char *phase, int trial, uint64_t start,
                   NSUInteger moved_bytes) {
    [command commit];
    uint64_t submitted = now_ns();
    [command waitUntilCompleted];
    uint64_t complete = now_ns();
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "Metal diagnostic failed: %s\n", command.error.localizedDescription.UTF8String);
        exit(1);
    }
    if (trial < 0) return;
    double duration = command.GPUEndTime - command.GPUStartTime;
    uint64_t device = command.GPUStartTime > 0 && duration >= 0 ? llround(duration * 1e9) : 0;
    printf("{\"phase\":\"%s\",\"trial\":%d,\"bytes\":%lu,"
           "\"submit_ns\":%llu,\"wall_ns\":%llu,\"gpu_ns\":%llu}\n",
           phase, trial, (unsigned long)moved_bytes, (unsigned long long)(submitted - start),
           (unsigned long long)(complete - start), (unsigned long long)device);
}

static id<MTLBuffer> buffer(id<MTLDevice> device, NSUInteger size, MTLResourceOptions options) {
    id<MTLBuffer> result = [device newBufferWithLength:size options:options];
    if (!result) {
        fprintf(stderr, "Metal diagnostic could not allocate %lu bytes\n", (unsigned long)size);
        exit(1);
    }
    return result;
}

int main(int argc, const char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: metal-phases trainer.metallib trials\n");
        return 2;
    }
    int trials = atoi(argv[2]);
    if (trials < 1 || trials > 10000) return 2;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) return 1;
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"forward_layer"];
        if (!function) return 1;
        id<MTLComputePipelineState> kernel = [device newComputePipelineStateWithFunction:function error:&error];
        if (!kernel) return 1;
        const Shape shape = {64, 512, 512, 0, 0};
        NSUInteger input_bytes = shape.batch * shape.width_in * sizeof(float);
        NSUInteger output_bytes = shape.batch * shape.width_out * sizeof(float);
        id<MTLBuffer> source = buffer(device, input_bytes, MTLResourceStorageModeShared);
        id<MTLBuffer> input = buffer(device, input_bytes, MTLResourceStorageModePrivate);
        id<MTLBuffer> weights = buffer(device, shape.width_in * shape.width_out * sizeof(float),
                                       MTLResourceStorageModeShared);
        id<MTLBuffer> bias = buffer(device, shape.width_out * sizeof(float), MTLResourceStorageModeShared);
        id<MTLBuffer> output = buffer(device, output_bytes, MTLResourceStorageModePrivate);
        id<MTLBuffer> readback = buffer(device, output_bytes, MTLResourceStorageModeShared);
        fill(source, 0.5f);
        fill(weights, 0.25f);
        fill(bias, 0.125f);

        for (int i = -5; i < trials; ++i) {
            @autoreleasepool {
                uint64_t start = now_ns();
                id<MTLCommandBuffer> upload = [queue commandBuffer];
                id<MTLBlitCommandEncoder> stage = [upload blitCommandEncoder];
                [stage copyFromBuffer:source sourceOffset:0 toBuffer:input destinationOffset:0 size:input_bytes];
                [stage endEncoding];
                report(upload, "shared_to_private", i, start, input_bytes);

                start = now_ns();
                id<MTLCommandBuffer> compute = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encode = [compute computeCommandEncoder];
                [encode setComputePipelineState:kernel];
                [encode setBuffer:input offset:0 atIndex:0];
                [encode setBuffer:weights offset:0 atIndex:1];
                [encode setBuffer:bias offset:0 atIndex:2];
                [encode setBuffer:output offset:0 atIndex:3];
                [encode setBytes:&shape length:sizeof(shape) atIndex:4];
                [encode dispatchThreads:MTLSizeMake(shape.batch * shape.width_out, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kernel.threadExecutionWidth * 4, 1, 1)];
                [encode endEncoding];
                report(compute, "dense_forward", i, start, 0);

                start = now_ns();
                id<MTLCommandBuffer> download = [queue commandBuffer];
                id<MTLBlitCommandEncoder> read = [download blitCommandEncoder];
                [read copyFromBuffer:output sourceOffset:0 toBuffer:readback destinationOffset:0 size:output_bytes];
                [read endEncoding];
                report(download, "private_to_shared", i, start, output_bytes);
                const float *result = readback.contents;
                for (NSUInteger j = 0; j < output_bytes / sizeof(float); ++j) {
                    if (result[j] != 64.125f) {
                        fprintf(stderr, "Metal diagnostic output mismatch\n");
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}
