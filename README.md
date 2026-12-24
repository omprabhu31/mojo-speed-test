# Python, Go and Mojo ML timing study

This repository implements the local CPU and Apple Metal portions of the study. It includes an isolated toolchain, deterministic fixtures, an independent float64 reference and a fresh-process timing harness. Linux CPU environments are resolved in the lockfile. Linux execution and the shared CUDA backend still need validation and implementation respectively.

Browse the [published results](results/README.md) for the raw timing records, verification and summaries on Apple M5.

## Run the benchmark

On Apple silicon macOS, start from the repository root. The launcher installs the pinned Pixi release after checking its published archive digest. Environment installation and source builds run before timed trials. All toolchains and generated files stay inside this checkout. [Pixi v0.86.0 release artifacts](https://github.com/prefix-dev/pixi/releases/tag/v0.86.0)

```sh
./scripts/study-env install --locked -e cpu
./scripts/study-env run --locked -e cpu doctor
./scripts/study-env run --locked -e cpu verify
./scripts/study-env run --locked -e cpu smoke
```

For the single-worker native CPU comparison, add `--backend native` to `verify`, `pilot` or `study`. For paired native Go and Mojo partition scaling, pass `--sweep 1 2 4 --compiled-only`. For the shared OpenBLAS row, use the same sweep without `--compiled-only` or `--backend native`. Python participates in the Smoke and Small single-worker native rows and in the shared OpenBLAS thread sweep.

For Metal, use Apple silicon with the macOS and Xcode requirements below. Select an installed Xcode and ensure `xcrun --find metal` succeeds. The doctor task builds the Metal library and runs a native Mojo device probe with checked readback.

```sh
./scripts/study-env install --locked -e metal
./scripts/study-env run --locked -e metal doctor
./scripts/study-env run --locked -e metal verify
./scripts/study-env run --locked -e metal smoke
```

The Metal training run includes the three drivers of the same custom Metal kernels and one Mojo-native GPU implementation. Both implementations keep features and weights resident during steady-state training. Add `--workload inference` on either shared backend to measure blocks of forward-only predictions after 20 fixed training updates. Inference reuses a resident batch, and verification checks every output logit against the independent reference. Use batch 1 for a small request and a larger batch to measure throughput.

Run a pilot before a study. This example uses the Medium shape and a 64-example batch. The software suppresses comparative speedups for smoke runs and for study comparisons without ten valid matched blocks. Blocks must be at least 50 ms by default. A separate experiment may declare a shorter threshold with `--min-block-ms`, down to 10 ms. Keep the same step count and batch size for every driver in a matched comparison.

```sh
./scripts/study-env run --locked -e cpu pilot --preset medium --batch 64 --steps 100 --warmup 12
./scripts/study-env run --locked -e cpu study --preset medium --batch 64 --steps 200 --warmup 12 --seeds 17 29 41
./scripts/study-env run --locked -e cpu report --output "runs/EXAMPLE_RUN_DIRECTORY"
```

Replace `EXAMPLE_RUN_DIRECTORY` with the directory name printed by the study. Each run creates a fresh directory under `runs/`. It includes `metadata.json`, per-seed numerical verification, `trials.jsonl` and a regenerated `summary.json`. A fresh process runs every timed block. A failed process is retained as an error record in the corresponding trial. The currently exposed training boundaries are build wall time, synchronised steady-state wall time and process wall time. Process wall time includes setup and the configured warm-up. The end-to-end benchmark does not collect per-kernel device timestamps, allocation peaks or per-request inference tails. The standalone diagnostic below measures Metal device time and staging for one dense layer.

### Local M5 study settings

Use `./scripts/study-env run --locked -e PROFILE study --preset medium --batch 64 --seeds 17 29 41` with the profile and additional arguments below. The default is ten trials per seed per variant. Run the rows sequentially on an otherwise idle host. The native CPU sweep measures Go and Mojo at one, two and four partitions. The shared CPU sweep uses one, two and four OpenBLAS threads with Python, Go and Mojo.

| Measurement | Profile | Additional arguments |
| --- | --- | --- |
| Shared CPU training | `cpu` | `--steps 140 --warmup 12 --sweep 1 2 4` |
| Shared and native Metal training | `metal` | `--steps 160 --warmup 12` |
| Native CPU training | `cpu` | `--backend native --steps 14 --warmup 8 --sweep 1 2 4` |
| Shared CPU inference | `cpu` | `--workload inference --steps 300 --warmup 20` |
| Shared Metal inference | `metal` | `--workload inference --steps 500 --warmup 20` |

These settings yielded 750 qualified timing blocks on the Apple M5 study host. Each run directory preserves the measured configuration and trial data. Re-pilot the settings on a different machine before interpreting speedups.

### Matched native Python, Go and Mojo loops

The Medium native sweep measures compiled Go and Mojo builds. The three-language native comparison uses the Smoke shape and a batch of eight to keep repeated Python runs feasible. All three execute the FP32 training loops directly and use one worker. Python explicitly rounds operations to FP32, so its timings include that conversion cost. This is a comparison of the specified implementations and arithmetic contract.

Use `--backend native --preset smoke --batch 8 --steps 1500 --warmup 20 --min-block-ms 10` for the recorded native run. The 10 ms floor keeps timer quantisation small relative to the block even at the measured 1 µs granularity of the local Mojo clock. The 1,800-step pilot measured about 16 ms for the fastest driver, so the collection fixed 1,500 updates for all drivers before starting. A subsequent 1,500-step diagnostic separately checked the chosen length. The fastest driver's individual blocks must clear the floor to qualify. Collect ten fresh-process trials per seed for seeds 17, 29 and 41. The published OpenBLAS and Metal comparisons use the default 50 ms floor.

For the shared OpenBLAS control at the same Smoke shape and batch size, use `--preset smoke --batch 8 --steps 36000 --warmup 100`. The measured work per update is the same model and shape, and the sampling block length reflects the different per-update time.

The [Lloyd k-means study](experiments/kmeans/README.md) checks the native performance question using ordinary double-precision Python floats. It trains a clustering model on CPU and includes separate scalar and SIMD distance implementations. It also adds Rust, NumPy, Numba and Python calling a Mojo extension, to show [when it is worth leaving Python](results/kmeans-leaving-python/report.md) and [what was slowing Mojo down](results/kmeans-full-simd/report.md). Rust and Numba need `./scripts/study-env install --locked -e rust` and `./scripts/study-env install --locked -e numba`. The MLP comparisons cover Python, Go and Mojo only.

### Metal phase diagnostic

Run this after the Metal doctor task has built the shared shader library. The diagnostic records host submission time, host time through synchronisation and Metal device timestamps. It uses an explicit 128 KiB shared-to-private blit, the shared kernel for one width-512 dense layer at batch 64, and a 128 KiB private-to-shared readback. These are separate command buffers with verified results. The staging path describes an explicit copy on unified memory.

```sh
./scripts/study-env run --locked -e metal xcrun -sdk macosx clang -O3 -fobjc-arc \
  -framework Foundation -framework Metal analysis/metal_phases.m -o build/shared-metal/metal-phases
./scripts/study-env run --locked -e metal build/shared-metal/metal-phases \
  build/shared-metal/trainer.metallib 30
```

To make a comparison chart from completed studies on the same host, pass their run directories to the plotter. It uses per-seed timing medians from the regenerated summaries.

```sh
./scripts/study-env run --locked -e cpu python analysis/compare.py \
  runs/CPU_RUN runs/METAL_RUN --output runs/comparison.html
```

If a build or device check fails, confirm the profile, architecture and selected Xcode, and run `doctor` again. Rebuild after moving a checkout to another directory. Build and environment paths are generated for the current checkout. The `cuda` profile is a locked dependency target. CUDA timings require a supported Linux host and a shared CUDA implementation.

The three languages in the study are Python, Go and Mojo. The Python runner uses CPython, the standard Python interpreter, with a pinned version and build so readers can reproduce the runtime being timed.

## Research questions

1. How do Python, Go and Mojo compare on the same scalar CPU workload?
2. How do native Go and Mojo CPU kernels scale with worker count? How does the shared CPU configuration scale with OpenBLAS thread count for each of the three drivers?
3. When all three drive the same optimised CPU and GPU kernels, how much time goes into dispatch, data movement and training?
4. How does Mojo's own GPU implementation compare with the shared backend on the same GPU, and how sensitive are the Mojo results to compiler release?

Mojo performance is the subject of the study. Claims about matching C++ performance or Rust parallelism would require separate baselines.

## Workload

Train a two-hidden-layer multilayer perceptron for multiclass classification. Each training step runs dense matrix products, bias addition, ReLU, stable softmax cross-entropy, backpropagation and an Adam update. Matrix multiplication stresses arithmetic throughput. Activation, loss and optimiser operations exercise memory access, reductions and elementwise arithmetic. Fixed-batch inference reuses the trained model and gives a separate latency and throughput measurement.

Use seeded synthetic data generated once per fixture by a locked Python tool. Generate labels using a fixed teacher network with seeded noise. Store inputs, integer labels, initial weights and batch order in documented little-endian binary fixtures, with a shape and dtype manifest and SHA-256 checksums. Every runner reads the same bytes. Keep three dataset and initialisation seeds distinct from the seed used to shuffle trial order. Use a held-out validation fixture to check the learning curve outside training timings.

| Preset | Input width | Hidden widths | Classes | Training batch candidates |
| --- | ---: | --- | ---: | --- |
| Smoke | 16 | 32, 16 | 4 | 8 |
| Small | 128 | 128, 64 | 16 | 16, 64 |
| Medium | 512 | 512, 256 | 32 | 64, 256 |
| Large | 1,024 | 2,048, 1,024 | 64 | 128, 512 |

### Fixture and arithmetic format

The fixture starts with six little-endian signed 32-bit integers giving training rows, input width, first hidden width, second hidden width, class count and validation rows. The remainder is row-major training features, training labels, alternating weights and biases for the three layers, validation features and validation labels. Features and parameters are binary32, and labels are signed 32-bit integers. The generator applies the training permutation before writing the file so every runner can cycle through the same contiguous batches. Data, training order and parameter initialisation use separate deterministic seed streams.

The arithmetic uses row-major matrix products, FP32 values and accumulation, native exponential and logarithm, a batch-mean softmax loss, and ReLU derivative zero at zero. The Adam learning rate is 0.001 with betas 0.9 and 0.999, epsilon 1e-8 after the square root, and FP64 bias-correction factors rounded to FP32. Shared CPU uses OpenBLAS accumulation order. Explicit nested CPU loops accumulate dot products in increasing input order. CPython emulates operation-level FP32 round trips, while native toolchains may generate SIMD for independent outputs. The current native timing rows therefore describe the selected CPU builds and their generated code. Metal uses safe FP32 math with contraction off in the shared shader, and Mojo uses `--fp-mode contract=off` for the native builds.

The numerical gates check the full state after every update in the 1-step and 3-step verification sequences against a NumPy float64 reference. Fixed absolute and relative tolerances are 2e-5/2e-4 for parameters, 3e-6/3e-4 for gradients, 5e-7/3e-4 for first moments, and 1e-8/6e-4 for second moments. Loss uses 2e-6/5e-5. Inference logits use 5e-5/5e-4 after the fixed pretraining sequence. The verifier recomputes the independent forward and backward pass at the preceding checkpoint. It checks each gradient before using it as input to an independent Adam update. This preserves the tolerances when a near-zero gradient is sensitive to FP32 cancellation. The verifier also records holdout metrics for the driver and an independent training run. Inference verification compares all logits for the fixed driver-trained checkpoint.

### Preset selection

Use a pilot to fix batches, step counts, dataset sizes and memory limits before collecting results. Scalar Python runs the smoke and small presets, with the same matched configurations run in Go and Mojo. Larger cases belong to the optimised configurations. Measure inference at batch 1 and at a throughput-oriented batch size for each eligible preset. Declare which combinations are in scope before running the study. Include Large in the advertised macOS suite only if the pilot records fixture size and peak memory with enough headroom on the 16 GiB unified-memory host.

Use FP32 for arrays and the main computation. Define the scalar arithmetic contract before implementation, including how Python's binary64 built-ins are rounded, accumulation precision, FMA policy, stable softmax, loss reduction, ReLU at zero, and the exact Adam variant. Disable reduced-precision modes such as TF32 in the main GPU suite and verify backend settings. Record FMA and reduction differences within the FP32 comparison. A future mixed-precision experiment would have its own table and correctness gates. [NVIDIA cuBLAS precision controls](https://docs.nvidia.com/cuda/cublas/index.html)

## Benchmark configurations

| Configuration | Drivers | Intended comparison |
| --- | --- | --- |
| Matched scalar CPU | Python, Go, Mojo | Explicit loops, matching loop order and arithmetic contract, one worker. Freeze compiler flags with auto-vectorisation disabled where supported and inspect the hot loop machine code. Report any auto-vectorised build that cannot be disabled in a distinct configuration. Record any extra FP32 emulation cost in the Python runner. |
| Native parallel CPU | Go, Mojo | Matching work partition, preallocated buffers, and worker counts. Measure SIMD or tiling changes separately from adding workers where the toolchains allow it. |
| Shared optimised CPU | Python, Go, Mojo | The same OpenBLAS build for GEMMs and the same compiled pointwise and reduction code behind a small C ABI. Pin the OpenBLAS build string per platform. Compare single-thread execution and controlled library thread counts, with Apple results scoped to OpenBLAS. |
| Shared GPU | Python, Go, Mojo | Every driver calls the same device kernels through a C ABI. Use a common operation sequence, stream or command-queue policy, allocation strategy and precision settings. |
| Native Mojo GPU | Mojo | Compile and launch Mojo GPU kernels, first for individual operations and then for the full device-resident training step. Compare against the matched shared backend on the same machine. |

For the shared configurations, expose operations individually so the three drivers still schedule the training step. Use Python `ctypes`, Go `cgo` and Mojo's C FFI. Use opaque C-owned handles for device state and buffers. Resolve the pinned shared library by absolute path through each driver’s platform loader or linker configuration, verify the loaded build, and use the same batching of calls. Measure an empty ABI call and a small operation independently to explain dispatch costs. These rows compare language bindings and orchestration, with substantial computation delegated to the same library. Native-parallel rows report the chosen kernel implementations and their optimisations.

On Apple silicon, the shared library exports a C ABI from an Objective-C Metal wrapper. For custom Metal kernels, use safe math, precise FP32 functions and the contraction policy defined by the arithmetic contract. The measured Metal implementation uses a custom FP32 kernel. MPS matrix multiplication is a possible additional configuration if it can pass the same precision contract. Use native Mojo Metal kernels for the Mojo-specific path. On Linux with a supported NVIDIA GPU, use CUDA kernels plus cuBLAS in the shared library. Comparisons stay within a machine, backend and precision mode. Profiles with failed backend or precision checks produce an explicit skipped record and reason. [Modular GPU hardware compatibility](https://max.modular.com/gpu/hardware-compatibility/), [Apple Metal math modes](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode), [Mojo C FFI](https://mojolang.org/docs/manual/c-ffi/)

## Correctness gates

- Generate a small independent NumPy float64 reference. Check forward outputs, loss, gradients, Adam state and parameters after one and several steps. Validate selected gradients by finite differences and include extreme logits, a non-square GEMM, and a batch that exercises boundary handling.
- Derive and publish per-tensor absolute and relative tolerances from the FP32 arithmetic contract and independent float64 reference before the pilot. Use the pilot to verify the gates and investigate failures before timings. Require finite results, matching fixture hashes and step counts, and comparable held-out loss and accuracy for each seed. Persist the validation result for every executable and configuration.
- For GPU rows, verify the reported adapter, demonstrate that kernels execute on it, and compare GPU readback against the reference. Check output buffers outside steady-state timing so validation introduces no forced transfer into the timed path.
- For CPU scaling, verify effective thread settings, prevent nested parallelism, and report worker count or BLAS thread count with each record. Python's library-managed CPU scaling is reported with the shared-library configuration.

## Timing protocol

| Metric | Measurement boundary |
| --- | --- |
| Build | External wall clock for Go and Mojo release builds, plus CUDA or Metal kernel compilation where applicable. Record cold and warm build caches separately. Python has no equivalent native build in the scalar row. |
| Startup and first result | External wall clock from a fresh process to a checked result, with files already generated. Record import or binary launch, backend initialisation and first training step as subphases where measurable. |
| Steady-state training | Wall time for a fixed block of updates with reusable buffers and setup completed. Report time per step and examples per second. Use a preloaded fixture and keep the device dataset resident for GPU compute measurements. |
| GPU device and transfer time | Use device timestamps where the backend exposes comparable events. Measure host dispatch with a matching synchronised wall-clock boundary. Record upload, readback and transfer-inclusive training separately. On Metal, document storage modes and measure staging or synchronisation costs for unified memory. |
| Inference | Synchronised per-request wall time for latency and fixed-block wall time for throughput. Report median and a tail percentile only at a sample count suited to that percentile. |
| End-to-end training | Wall time from process launch through fixture loading, device setup and upload where applicable, the fixed training schedule and final metrics. Keep fixture generation and tool installation outside this boundary. |

Use a monotonic host clock. For GPU blocks, drain previously queued work before starting the host timer and wait for completion before stopping it. Use the device clock only for device intervals. Keep stage-level instrumentation and profiling in separate diagnostic runs because extra timers or synchronisations can change throughput. Record peak host memory and, where reliably available, device allocation or working set with its measurement definition. [CUDA asynchronous timing](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)

Start with 10 independent fresh-process trials per seed and configuration. The pilot sets the untimed warm-up length and timed block length for each matched workload. Reset model and optimiser state after warm-up and restore the same input cursor before the measured block. Run the same fixed number of updates in each matched configuration. Randomise execution order within matched blocks using a recorded schedule seed. Use several sessions with repeated anchor configurations to detect thermal or clock drift. Record host, OS, CPU topology, GPU, driver, RAM, toolchain versions, source revision, flags, power mode, thermal observations and thread settings. On macOS log power source with `pmset -g batt` and sample `ProcessInfo.thermalState` at trial boundaries where available. Keep the host on mains power where applicable and run one timed process at a time.

Retain raw trials, validation records, skips and failures. Report per-seed medians and interquartile ranges. Use Python as the baseline for each three-driver comparison, one worker in the same implementation for CPU scaling, and the shared GPU backend driven by Mojo for the native Mojo GPU comparison. Within each seed, take the median of paired baseline-to-candidate wall-time ratios across fresh-process trial blocks. Report a 95% percentile bootstrap interval with 10,000 resamples of whole matched blocks within each seed. Summarise across seeds by taking the median and range of the three seed-level estimates. Label inference tails and speedups by their timing boundary and publish the analysis rules before collection. Per-step samples within one block describe latency and do not count as independent trials. Publish the exclusion policy before collecting data. A run invalidated by a recorded environmental failure remains in the raw data. Plot latency versus batch size, scaling versus CPU workers, and separate GPU device and transfer-inclusive timings.

## Isolated reproduction workflow

Use a project-local Pixi installation and locked environments named `cpu`, `metal` and `cuda`. The CPU profile targets Apple silicon macOS and x86-64 Linux. The Metal profile targets Apple silicon macOS. The CUDA profile targets Linux with a compatible NVIDIA GPU. Verify both CPU platform solves before advertising support. Use Mojo 1.3.0 as the initial stable candidate, with MAX Core 26.8 for native CPU partitioning and MAX 26.8 in both GPU profiles for `max.gpu.host.DeviceContext`, all from the stable Modular channel (`https://conda.modular.com/max`). Lock the corresponding layout package if native kernels import it. Record exact package builds after the environment solve and smoke runs. For Metal, target macOS 15 or later with Xcode 16 or later and the matching Metal tools for the shared build. For CUDA, target NVIDIA driver 580 or later and a pinned CUDA 13.x toolkit compatible with the selected driver and GPU. A nightly comparison gets a separate environment, revision and results directory. [Mojo releases](https://mojolang.org/releases/), [MAX releases](https://max.modular.com/releases/), [MAX GPU runtime](https://max.modular.com/api/mojo/max/gpu/host/device_context/), [GPU prerequisites](https://max.modular.com/gpu/hardware-compatibility/), [Pixi for Mojo](https://mojolang.org/docs/pixi/)

Clone this repository and run the CPU or Metal commands above from its root. The launcher installs the pinned Pixi binary and sets up the project-local caches. The lockfile pins the language toolchains and numerical libraries. Host GPU drivers, SDKs and system frameworks are separate prerequisites.

Use `fixtures` to generate and checksum inputs, `verify` to check the numerical results, and `smoke` to check the complete execution path. Use `pilot` to establish a timing block length before running `study`. Each study starts a new run directory. Use `report` to regenerate its summary. For an interrupted run, start a fresh invocation and retain the incomplete directory separately.

The launcher, package cache, temporary files and machine-local settings go under `.study/`. Pixi environments go under `.pixi/`, fixtures under `fixtures/generated/`, binaries under `build/` and run outputs under `runs/`. The wrapper sets absolute project-local paths for `PIXI_HOME`, `PIXI_CACHE_DIR`, `MODULAR_CACHE_DIR`, `MODULAR_MAX_CACHE_DIR`, `TMPDIR`, Go’s `GOCACHE` and `GOMODCACHE`, and other runtime caches before installation or execution. Set `PIXI_NO_CONFIG=1` to skip user and system config, keep channels in `pixi.toml`, and use `GOTOOLCHAIN=local`. Invoke every task through `./scripts/study-env run --locked -e PROFILE` so the wrapper sets the isolated environment. It checks resolved executable paths and keeps downloads out of the timing phase. Publish source, lockfiles, schema, analysis scripts and small representative results. Ignore environment files, caches, binaries and generated fixtures. [Pixi cache settings](https://pixi.prefix.dev/latest/reference/environment_variables/), [MAX cache settings](https://max.modular.com/environment-variables/), [Go toolchain selection](https://go.dev/doc/toolchain)

## Implementation order

1. Validate the isolated CPU toolchains and a minimal Metal GPU kernel. Probe the shared C ABI from all three languages. Check a Linux CUDA host when available.
2. Agree on the arithmetic, fixture and result schemas. Build the reference and three scalar CPU runners. Run the correctness and timing smoke tests.
3. Build the native CPU scaling and shared OpenBLAS configurations. Verify worker counts and compare the effects of threading and vectorisation.
4. Build the shared GPU backend and native Mojo GPU runner. Measure device-resident and end-to-end modes on the same machine. Record Linux CUDA verification when a supported host is available.
5. Freeze the protocol after the pilot. Run the study, generate tables and figures, and reproduce the README instructions from a fresh checkout before publishing. Codex leads implementation and Grok reviews the benchmark code and reproduction workflow.
