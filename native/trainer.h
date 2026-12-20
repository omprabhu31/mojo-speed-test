#ifndef STUDY_TRAINER_H
#define STUDY_TRAINER_H
#include <stddef.h>
#include <stdint.h>

typedef struct Study Study;

/* The owner creates one handle per run. No mutable buffers cross the ABI. */
Study *study_open(const char *path, int batch);
void study_close(Study *s);
void study_reset(Study *s);
void study_forward(Study *s);
void study_loss(Study *s);
float study_finish(Study *s);
void study_backward(Study *s);
void study_update(Study *s);
void study_inference(Study *s);
int study_export_logits(Study *s, const char *path);
size_t study_state_size(Study *s);
void study_copy_state(Study *s, float *out);
int study_export(Study *s, const char *path);
int study_write_floats(const char *path, const float *data, size_t count);
uint64_t study_now_ns(void);
const char *study_library_path(void);
#endif
