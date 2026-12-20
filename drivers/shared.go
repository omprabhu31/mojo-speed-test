package main

/*
#cgo CFLAGS: -I${SRCDIR}/../native
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdlib.h>
#include "trainer.h"

typedef struct {
	void *image;
	Study *(*open)(const char *, int);
	void (*close)(Study *);
	void (*reset)(Study *);
	void (*forward)(Study *);
	void (*loss)(Study *);
	void (*backward)(Study *);
	void (*update)(Study *);
	float (*finish)(Study *);
	void (*inference)(Study *);
	int (*export_logits)(Study *, const char *);
	int (*export_state)(Study *, const char *);
	uint64_t (*now)(void);
	const char *(*path)(void);
} API;

static int load_api(API *a, const char *path) {
	a->image = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!a->image) return 0;
	#define LOAD(field, symbol) do { \
		a->field = dlsym(a->image, symbol); \
		if (!a->field) { dlclose(a->image); return 0; } \
	} while (0)
	LOAD(open, "study_open");
	LOAD(close, "study_close");
	LOAD(reset, "study_reset");
	LOAD(forward, "study_forward");
	LOAD(loss, "study_loss");
	LOAD(backward, "study_backward");
	LOAD(update, "study_update");
	LOAD(finish, "study_finish");
	LOAD(inference, "study_inference");
	LOAD(export_logits, "study_export_logits");
	LOAD(export_state, "study_export");
	LOAD(now, "study_now_ns");
	LOAD(path, "study_library_path");
	#undef LOAD
	return 1;
}

static void unload_api(API *a) { dlclose(a->image); }
static Study *open_state(API *a, const char *path, int batch) { return a->open(path, batch); }
static void close_state(API *a, Study *s) { a->close(s); }
static void reset_state(API *a, Study *s) { a->reset(s); }
static void forward(API *a, Study *s) { a->forward(s); }
static void loss(API *a, Study *s) { a->loss(s); }
static void backward(API *a, Study *s) { a->backward(s); }
static void update(API *a, Study *s) { a->update(s); }
static float finish(API *a, Study *s) { return a->finish(s); }
static void inference(API *a, Study *s) { a->inference(s); }
static int export_logits(API *a, Study *s, const char *path) { return a->export_logits(s, path); }
static int export_state(API *a, Study *s, const char *path) { return a->export_state(s, path); }
static uint64_t now(API *a) { return a->now(); }
static const char *library_path(API *a) { return a->path(); }
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"unsafe"
)

func parseCount(value string, minimum int) int {
	n, err := strconv.Atoi(value)
	if err != nil || n < minimum {
		panic("invalid count")
	}
	return n
}

func run() error {
	if len(os.Args) != 7 && len(os.Args) != 8 {
		return fmt.Errorf("usage: shared-go library fixture batch warmup steps output")
	}
	library := C.CString(os.Args[1])
	defer C.free(unsafe.Pointer(library))
	var api C.API
	if C.load_api(&api, library) != 1 {
		return fmt.Errorf("could not load the requested training library")
	}
	defer C.unload_api(&api)
	path := C.CString(os.Args[2])
	defer C.free(unsafe.Pointer(path))
	batch := parseCount(os.Args[3], 1)
	warmup := parseCount(os.Args[4], 0)
	steps := parseCount(os.Args[5], 1)
	predict := len(os.Args) == 8 && os.Args[7] == "inference"
	state := C.open_state(&api, path, C.int(batch))
	if state == nil {
		return fmt.Errorf("invalid fixture or batch")
	}
	defer C.close_state(&api, state)
	pretrain := warmup
	if predict {
		pretrain = 20
	}
	for range pretrain {
		C.forward(&api, state)
		C.loss(&api, state)
		C.backward(&api, state)
		C.update(&api, state)
	}
	if predict {
		for range warmup {
			C.inference(&api, state)
		}
		C.finish(&api, state)
	} else {
		C.reset_state(&api, state)
	}
	start := C.now(&api)
	if predict {
		for range steps {
			C.inference(&api, state)
		}
	} else {
		for range steps {
			C.forward(&api, state)
			C.loss(&api, state)
			C.backward(&api, state)
			C.update(&api, state)
		}
	}
	loss := C.finish(&api, state)
	elapsed := C.now(&api) - start
	if os.Args[6] != "-" {
		output := C.CString(os.Args[6])
		defer C.free(unsafe.Pointer(output))
		if predict {
			if C.export_logits(&api, state, output) != 1 {
				return fmt.Errorf("could not export logits")
			}
		} else if C.export_state(&api, state, output) != 1 {
			return fmt.Errorf("could not export state")
		}
	}
	return json.NewEncoder(os.Stdout).Encode(struct {
		Elapsed uint64  `json:"elapsed_ns"`
		Loss    float32 `json:"loss"`
		Library string  `json:"loaded_library"`
	}{uint64(elapsed), float32(loss), C.GoString(C.library_path(&api))})
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
