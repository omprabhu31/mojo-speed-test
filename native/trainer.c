#include "trainer.h"
#include <cblas.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int in, out;
    float *w, *b, *activation, *delta, *dw, *db;
    float *mw, *vw, *mb, *vb;
} Layer;

struct Study {
    int rows, batch, iteration, cursor;
    float *features, *initial;
    int32_t *labels;
    float last_loss;
    Layer layers[3];
};

static size_t weights(const Layer *layer) {
    return (size_t)layer->in * layer->out;
}

static int alloc_layer(Layer *layer, int in, int out, int batch) {
    layer->in = in;
    layer->out = out;
    size_t w = weights(layer), activations = (size_t)batch * out;
    layer->w = calloc(w, sizeof(float));
    layer->b = calloc(out, sizeof(float));
    layer->activation = calloc(activations, sizeof(float));
    layer->delta = calloc(activations, sizeof(float));
    layer->dw = calloc(w, sizeof(float));
    layer->db = calloc(out, sizeof(float));
    layer->mw = calloc(w, sizeof(float));
    layer->vw = calloc(w, sizeof(float));
    layer->mb = calloc(out, sizeof(float));
    layer->vb = calloc(out, sizeof(float));
    return layer->w && layer->b && layer->activation && layer->delta && layer->dw
        && layer->db && layer->mw && layer->vw && layer->mb && layer->vb;
}

void study_close(Study *s) {
    if (!s) return;
    for (int i = 0; i < 3; ++i) {
        Layer *l = &s->layers[i];
        free(l->w); free(l->b); free(l->activation); free(l->delta);
        free(l->dw); free(l->db); free(l->mw); free(l->vw); free(l->mb); free(l->vb);
    }
    free(s->features);
    free(s->labels);
    free(s->initial);
    free(s);
}

static size_t parameter_count(Study *s) {
    size_t count = 0;
    for (int i = 0; i < 3; ++i) count += weights(&s->layers[i]) + s->layers[i].out;
    return count;
}

Study *study_open(const char *path, int batch) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    Study *s = calloc(1, sizeof(*s));
    int32_t shape[6];
    if (!s || fread(shape, sizeof(int32_t), 6, file) != 6) goto fail;
    for (int i = 0; i < 6; ++i) {
        if (shape[i] <= 0 || shape[i] > 65536) goto fail;
    }
    if (batch <= 0 || shape[0] % batch != 0) goto fail;
    s->rows = shape[0];
    s->batch = batch;
    for (int i = 0; i < 3; ++i) {
        if (!alloc_layer(&s->layers[i], shape[i + 1], shape[i + 2], batch)) goto fail;
    }
    size_t feature_count = (size_t)s->rows * shape[1];
    size_t count = parameter_count(s);
    s->features = malloc(feature_count * sizeof(float));
    s->labels = malloc((size_t)s->rows * sizeof(int32_t));
    s->initial = malloc(count * sizeof(float));
    if (!s->features || !s->labels || !s->initial) goto fail;
    if (fread(s->features, sizeof(float), feature_count, file) != feature_count
            || fread(s->labels, sizeof(int32_t), s->rows, file) != (size_t)s->rows
            || fread(s->initial, sizeof(float), count, file) != count) goto fail;
    for (int i = 0; i < s->rows; ++i) {
        if (s->labels[i] < 0 || s->labels[i] >= shape[4]) goto fail;
    }
    fclose(file);
    study_reset(s);
    return s;
fail:
    fclose(file);
    study_close(s);
    return NULL;
}

void study_reset(Study *s) {
    const float *initial = s->initial;
    for (int i = 0; i < 3; ++i) {
        Layer *l = &s->layers[i];
        size_t w = weights(l) * sizeof(float), b = (size_t)l->out * sizeof(float);
        memcpy(l->w, initial, w);
        initial += weights(l);
        memcpy(l->b, initial, b);
        initial += l->out;
        memset(l->mw, 0, w); memset(l->vw, 0, w); memset(l->dw, 0, w);
        memset(l->mb, 0, b); memset(l->vb, 0, b); memset(l->db, 0, b);
    }
    s->iteration = 0;
    s->cursor = 0;
}

void study_forward(Study *s) {
    const float *x = s->features + (size_t)s->cursor * s->layers[0].in;
    for (int i = 0; i < 3; ++i) {
        Layer *l = &s->layers[i];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s->batch, l->out, l->in,
            1, x, l->in, l->w, l->out, 0, l->activation, l->out);
        for (int r = 0; r < s->batch; ++r) {
            for (int c = 0; c < l->out; ++c) {
                size_t index = (size_t)r * l->out + c;
                float value = l->activation[index] + l->b[c];
                l->activation[index] = i < 2 && value < 0 ? 0 : value;
            }
        }
        x = l->activation;
    }
}

void study_loss(Study *s) {
    Layer *l = &s->layers[2];
    float loss = 0;
    for (int r = 0; r < s->batch; ++r) {
        const float *logits = l->activation + (size_t)r * l->out;
        float *delta = l->delta + (size_t)r * l->out;
        float top = logits[0], sum = 0;
        int label = s->labels[s->cursor + r];
        for (int c = 1; c < l->out; ++c) if (logits[c] > top) top = logits[c];
        for (int c = 0; c < l->out; ++c) {
            delta[c] = expf(logits[c] - top);
            sum += delta[c];
        }
        loss += logf(sum) - (logits[label] - top);
        for (int c = 0; c < l->out; ++c)
            delta[c] = (delta[c] / sum - (c == label)) / s->batch;
    }
    s->last_loss = loss / s->batch;
}

float study_finish(Study *s) { return s->last_loss; }

void study_backward(Study *s) {
    for (int i = 2; i >= 0; --i) {
        Layer *l = &s->layers[i];
        const float *x = i ? s->layers[i - 1].activation
            : s->features + (size_t)s->cursor * l->in;
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, l->in, l->out, s->batch,
            1, x, l->in, l->delta, l->out, 0, l->dw, l->out);
        memset(l->db, 0, (size_t)l->out * sizeof(float));
        for (int r = 0; r < s->batch; ++r)
            for (int c = 0; c < l->out; ++c)
                l->db[c] += l->delta[(size_t)r * l->out + c];
        if (i) {
            Layer *prev = &s->layers[i - 1];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, s->batch, l->in, l->out,
                1, l->delta, l->out, l->w, l->out, 0, prev->delta, l->in);
            for (size_t j = 0; j < (size_t)s->batch * l->in; ++j)
                if (prev->activation[j] <= 0) prev->delta[j] = 0;
        }
    }
}

static void adam(float *p, const float *g, float *m, float *v, size_t n, float c1, float c2) {
    for (size_t i = 0; i < n; ++i) {
        m[i] = 0.9f * m[i] + 0.1f * g[i];
        v[i] = 0.999f * v[i] + 0.001f * (g[i] * g[i]);
        p[i] -= 0.001f * (m[i] / c1) / (sqrtf(v[i] / c2) + 1e-8f);
    }
}

void study_update(Study *s) {
    ++s->iteration;
    float c1 = (float)(1 - pow(0.9, s->iteration));
    float c2 = (float)(1 - pow(0.999, s->iteration));
    for (int i = 0; i < 3; ++i) {
        Layer *l = &s->layers[i];
        adam(l->w, l->dw, l->mw, l->vw, weights(l), c1, c2);
        adam(l->b, l->db, l->mb, l->vb, l->out, c1, c2);
    }
    s->cursor = (s->cursor + s->batch) % s->rows;
}

size_t study_state_size(Study *s) { return 4 * parameter_count(s); }

void study_copy_state(Study *s, float *out) {
    for (int i = 0; i < 3; ++i) {
        Layer *l = &s->layers[i];
        const float *values[] = {l->w, l->b, l->dw, l->db, l->mw, l->mb, l->vw, l->vb};
        for (int j = 0; j < 8; ++j) {
            size_t n = j % 2 ? (size_t)l->out : weights(l);
            memcpy(out, values[j], n * sizeof(float));
            out += n;
        }
    }
}

int study_export(Study *s, const char *path) {
    size_t count = study_state_size(s);
    float *data = malloc(count * sizeof(float));
    if (!data) return 0;
    study_copy_state(s, data);
    int ok = study_write_floats(path, data, count);
    free(data);
    return ok;
}

void study_inference(Study *s) {
    study_forward(s);
    s->last_loss = s->layers[2].activation[0];
}

int study_export_logits(Study *s, const char *path) {
    Layer *output = &s->layers[2];
    return study_write_floats(path, output->activation, (size_t)s->batch * output->out);
}
