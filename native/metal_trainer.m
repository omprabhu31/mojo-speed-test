#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "trainer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t batch, width_in, width_out, offset, relu;
} Shape;

typedef struct {
    uint32_t count;
    float c1, c2;
} Adam;

@interface TrainingLayer : NSObject
@property int widthIn;
@property int widthOut;
@property (strong) id<MTLBuffer> weights;
@property (strong) id<MTLBuffer> bias;
@property (strong) id<MTLBuffer> initialWeights;
@property (strong) id<MTLBuffer> initialBias;
@property (strong) id<MTLBuffer> activation;
@property (strong) id<MTLBuffer> delta;
@property (strong) id<MTLBuffer> dw;
@property (strong) id<MTLBuffer> db;
@property (strong) id<MTLBuffer> mw;
@property (strong) id<MTLBuffer> mb;
@property (strong) id<MTLBuffer> vw;
@property (strong) id<MTLBuffer> vb;
@end
@implementation TrainingLayer
@end

@interface MetalStudy : NSObject
@property int rows;
@property int batch;
@property int cursor;
@property int iteration;
@property BOOL predicting;
@property (strong) id<MTLDevice> device;
@property (strong) id<MTLCommandQueue> queue;
@property (strong) id<MTLCommandBuffer> command;
@property (strong) id<MTLCommandBuffer> lastCommand;
@property (strong) id<MTLBuffer> features;
@property (strong) id<MTLBuffer> labels;
@property (strong) id<MTLBuffer> losses;
@property (strong) NSArray<TrainingLayer *> *layers;
@property (strong) NSDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@end
@implementation MetalStudy
@end

static id<MTLBuffer> make_buffer(id<MTLDevice> device, size_t elements) {
    return [device newBufferWithLength:elements * sizeof(float) options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> read_buffer(id<MTLDevice> device, FILE *file, size_t elements) {
    id<MTLBuffer> buffer = make_buffer(device, elements);
    if (!buffer || fread(buffer.contents, sizeof(float), elements, file) != elements) return nil;
    return buffer;
}

static TrainingLayer *read_layer(id<MTLDevice> device, FILE *file, int a, int b, int batch) {
    TrainingLayer *layer = [TrainingLayer new];
    size_t weights = (size_t)a * b, activations = (size_t)batch * b;
    layer.widthIn = a;
    layer.widthOut = b;
    layer.initialWeights = read_buffer(device, file, weights);
    layer.initialBias = read_buffer(device, file, b);
    layer.weights = make_buffer(device, weights);
    layer.bias = make_buffer(device, b);
    layer.activation = make_buffer(device, activations);
    layer.delta = make_buffer(device, activations);
    layer.dw = make_buffer(device, weights);
    layer.db = make_buffer(device, b);
    layer.mw = make_buffer(device, weights);
    layer.mb = make_buffer(device, b);
    layer.vw = make_buffer(device, weights);
    layer.vb = make_buffer(device, b);
    if (!layer.initialWeights || !layer.initialBias || !layer.weights || !layer.bias
        || !layer.activation || !layer.delta || !layer.dw || !layer.db || !layer.mw
        || !layer.mb || !layer.vw || !layer.vb) return nil;
    return layer;
}

static NSDictionary<NSString *, id<MTLComputePipelineState>> *pipelines(id<MTLDevice> device) {
    NSError *error = nil;
    const char *source = getenv("STUDY_METAL_SOURCE");
    if (!source) return nil;
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:source]];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    if (!library) {
        fprintf(stderr, "Metal library: %s\n", error.localizedDescription.UTF8String);
        return nil;
    }
    NSMutableDictionary *result = [NSMutableDictionary new];
    for (NSString *name in @[@"forward_layer", @"cross_entropy", @"weight_gradient",
            @"propagate", @"adam_update"]) {
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) return nil;
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function error:&error];
        if (!state) {
            fprintf(stderr, "Metal pipeline: %s\n", error.localizedDescription.UTF8String);
            return nil;
        }
        result[name] = state;
    }
    return result;
}

Study *study_open(const char *path, int batch) {
    @autoreleasepool {
        MetalStudy *s = [MetalStudy new];
        s.device = MTLCreateSystemDefaultDevice();
        s.queue = [s.device newCommandQueue];
        s.pipelines = pipelines(s.device);
        if (!s.device || !s.queue || !s.pipelines || batch <= 0) return NULL;
        FILE *file = fopen(path, "rb");
        if (!file) return NULL;
        int32_t shape[6];
        if (fread(shape, sizeof(int32_t), 6, file) != 6) {
            fclose(file);
            return NULL;
        }
        for (int i = 0; i < 6; ++i) {
            if (shape[i] <= 0 || shape[i] > 65536) {
                fclose(file);
                return NULL;
            }
        }
        if (shape[0] % batch != 0) {
            fclose(file);
            return NULL;
        }
        s.rows = shape[0];
        s.batch = batch;
        s.features = read_buffer(s.device, file, (size_t)s.rows * shape[1]);
        s.labels = read_buffer(s.device, file, s.rows);
        s.losses = make_buffer(s.device, batch);
        NSMutableArray *layers = [NSMutableArray new];
        for (int i = 0; i < 3; ++i) {
            TrainingLayer *layer = read_layer(s.device, file, shape[i+1], shape[i+2], batch);
            if (!layer) break;
            [layers addObject:layer];
        }
        fclose(file);
        if (!s.features || !s.labels || !s.losses || layers.count != 3) return NULL;
        const int32_t *labels = s.labels.contents;
        for (int i = 0; i < s.rows; ++i) {
            if (labels[i] < 0 || labels[i] >= shape[4]) return NULL;
        }
        s.layers = layers;
        Study *handle = (__bridge_retained void *)s;
        study_reset(handle);
        return handle;
    }
}

static void wait_for_gpu(MetalStudy *s) {
    [s.lastCommand waitUntilCompleted];
    if (s.lastCommand.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "Metal training failed: %s\n", s.lastCommand.error.localizedDescription.UTF8String);
        abort();
    }
}

void study_close(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge_transfer MetalStudy *)handle;
        wait_for_gpu(s);
    }
}

void study_reset(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        wait_for_gpu(s);
        s.lastCommand = nil;
        s.iteration = 0;
        s.predicting = NO;
        s.cursor = 0;
        for (TrainingLayer *l in s.layers) {
            memcpy(l.weights.contents, l.initialWeights.contents, l.weights.length);
            memcpy(l.bias.contents, l.initialBias.contents, l.bias.length);
            for (id<MTLBuffer> buffer in @[l.mw, l.mb, l.vw, l.vb, l.dw, l.db])
                memset(buffer.contents, 0, buffer.length);
        }
    }
}

static void dispatch(MetalStudy *s, NSString *name, NSUInteger count,
                     NSArray<id<MTLBuffer>> *buffers, const void *parameters, size_t bytes) {
    id<MTLComputePipelineState> pipeline = s.pipelines[name];
    id<MTLComputeCommandEncoder> encoder = [s.command computeCommandEncoder];
    if (!encoder) abort();
    [encoder setComputePipelineState:pipeline];
    for (NSUInteger i = 0; i < buffers.count; ++i)
        [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:parameters length:bytes atIndex:buffers.count];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(MIN(count, pipeline.threadExecutionWidth * 4), 1, 1)];
    [encoder endEncoding];
}

void study_forward(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        s.command = [s.queue commandBuffer];
        id<MTLBuffer> x = s.features;
        for (int i = 0; i < 3; ++i) {
            TrainingLayer *l = s.layers[i];
            Shape shape = {s.batch, l.widthIn, l.widthOut, i ? 0 : s.cursor * l.widthIn, i < 2};
            dispatch(s, @"forward_layer", (size_t)s.batch * l.widthOut,
                     @[x, l.weights, l.bias, l.activation], &shape, sizeof(shape));
            x = l.activation;
        }
    }
}

void study_loss(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        TrainingLayer *l = s.layers[2];
        Shape shape = {s.batch, l.widthIn, l.widthOut, s.cursor, 0};
        dispatch(s, @"cross_entropy", s.batch,
                 @[l.activation, s.labels, l.delta, s.losses], &shape, sizeof(shape));
    }
}

void study_backward(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        for (int i = 2; i >= 0; --i) {
            TrainingLayer *l = s.layers[i];
            id<MTLBuffer> x = i ? s.layers[i - 1].activation : s.features;
            Shape shape = {s.batch, l.widthIn, l.widthOut, i ? 0 : s.cursor * l.widthIn, 0};
            dispatch(s, @"weight_gradient", (size_t)l.widthIn * l.widthOut,
                     @[x, l.delta, l.dw, l.db], &shape, sizeof(shape));
            if (i)
                dispatch(s, @"propagate", (size_t)s.batch * l.widthIn,
                         @[l.delta, l.weights, x, s.layers[i - 1].delta], &shape, sizeof(shape));
        }
    }
}

void study_update(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        ++s.iteration;
        s.predicting = NO;
        Adam parameters = {0, 1 - pow(0.9, s.iteration), 1 - pow(0.999, s.iteration)};
        for (TrainingLayer *l in s.layers) {
            parameters.count = l.widthIn * l.widthOut;
            dispatch(s, @"adam_update", parameters.count, @[l.weights, l.dw, l.mw, l.vw],
                     &parameters, sizeof(parameters));
            parameters.count = l.widthOut;
            dispatch(s, @"adam_update", parameters.count, @[l.bias, l.db, l.mb, l.vb],
                     &parameters, sizeof(parameters));
        }
        [s.command commit];
        s.lastCommand = s.command;
        s.command = nil;
        s.cursor = (s.cursor + s.batch) % s.rows;
    }
}

float study_finish(Study *handle) {
    MetalStudy *s = (__bridge MetalStudy *)handle;
    wait_for_gpu(s);
    if (s.predicting) return ((const float *)s.layers[2].activation.contents)[0];
    float loss = 0;
    const float *values = s.losses.contents;
    for (int i = 0; i < s.batch; ++i) loss += values[i];
    return loss / s.batch;
}

size_t study_state_size(Study *handle) {
    MetalStudy *s = (__bridge MetalStudy *)handle;
    size_t count = 0;
    for (TrainingLayer *l in s.layers) count += (size_t)l.widthIn * l.widthOut + l.widthOut;
    return 4 * count;
}

void study_copy_state(Study *handle, float *out) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        wait_for_gpu(s);
        for (TrainingLayer *l in s.layers) {
            for (id<MTLBuffer> buffer in @[l.weights, l.bias, l.dw, l.db, l.mw, l.mb, l.vw, l.vb]) {
                memcpy(out, buffer.contents, buffer.length);
                out += buffer.length / sizeof(float);
            }
        }
    }
}

int study_export(Study *handle, const char *path) {
    size_t count = study_state_size(handle);
    float *data = malloc(count * sizeof(float));
    if (!data) return 0;
    study_copy_state(handle, data);
    int ok = study_write_floats(path, data, count);
    free(data);
    return ok;
}

void study_inference(Study *handle) {
    @autoreleasepool {
        MetalStudy *s = (__bridge MetalStudy *)handle;
        study_forward(handle);
        [s.command commit];
        s.lastCommand = s.command;
        s.command = nil;
        s.predicting = YES;
    }
}

int study_export_logits(Study *handle, const char *path) {
    MetalStudy *s = (__bridge MetalStudy *)handle;
    wait_for_gpu(s);
    TrainingLayer *output = s.layers[2];
    return study_write_floats(path, output.activation.contents, (size_t)s.batch * output.widthOut);
}
