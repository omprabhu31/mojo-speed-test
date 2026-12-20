#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// The first three dimensions describe an input-to-output layer.
struct Shape {
    uint batch, width_in, width_out, offset;
    uint relu;
};

kernel void forward_layer(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *b [[buffer(2)]],
                          device float *y [[buffer(3)]],
                          constant Shape &s [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= s.batch * s.width_out) return;
    uint row = i / s.width_out, col = i % s.width_out;
    float acc = 0;
    for (uint k = 0; k < s.width_in; ++k)
        acc += x[s.offset + row * s.width_in + k] * w[k * s.width_out + col];
    float value = acc + b[col];
    y[i] = s.relu ? max(value, 0.0f) : value;
}

kernel void cross_entropy(device const float *logits [[buffer(0)]],
                          device const int *labels [[buffer(1)]],
                          device float *delta [[buffer(2)]],
                          device float *loss [[buffer(3)]],
                          constant Shape &s [[buffer(4)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= s.batch) return;
    uint start = row * s.width_out;
    float top = logits[start], total = 0;
    int label = labels[s.offset + row];
    for (uint c = 1; c < s.width_out; ++c) top = max(top, logits[start + c]);
    for (uint c = 0; c < s.width_out; ++c) {
        delta[start + c] = exp(logits[start + c] - top);
        total += delta[start + c];
    }
    loss[row] = log(total) - (logits[start + label] - top);
    for (uint c = 0; c < s.width_out; ++c)
        delta[start + c] = (delta[start + c] / total - float(int(c) == label)) / float(s.batch);
}

kernel void weight_gradient(device const float *x [[buffer(0)]],
                            device const float *delta [[buffer(1)]],
                            device float *dw [[buffer(2)]],
                            device float *db [[buffer(3)]],
                            constant Shape &s [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= s.width_in * s.width_out) return;
    uint input = i / s.width_out, output = i % s.width_out;
    float weight = 0, bias = 0;
    for (uint row = 0; row < s.batch; ++row) {
        float error = delta[row * s.width_out + output];
        weight += x[s.offset + row * s.width_in + input] * error;
        if (input == 0) bias += error;
    }
    dw[i] = weight;
    if (input == 0) db[output] = bias;
}

kernel void propagate(device const float *delta [[buffer(0)]],
                      device const float *w [[buffer(1)]],
                      device const float *x [[buffer(2)]],
                      device float *previous [[buffer(3)]],
                      constant Shape &s [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= s.batch * s.width_in) return;
    uint row = i / s.width_in, col = i % s.width_in;
    float acc = 0;
    for (uint k = 0; k < s.width_out; ++k)
        acc += delta[row * s.width_out + k] * w[col * s.width_out + k];
    previous[i] = x[i] > 0 ? acc : 0;
}

struct Adam {
    uint count;
    float c1, c2;
};

kernel void adam_update(device float *params [[buffer(0)]],
                        device const float *gradient [[buffer(1)]],
                        device float *m [[buffer(2)]],
                        device float *v [[buffer(3)]],
                        constant Adam &a [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    float g = gradient[i];
    m[i] = 0.9f * m[i] + 0.1f * g;
    v[i] = 0.999f * v[i] + 0.001f * (g * g);
    params[i] -= 0.001f * (m[i] / a.c1) / (sqrt(v[i] / a.c2) + 1e-8f);
}
