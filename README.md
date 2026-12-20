# Python, Go and Mojo ML timing study

This repository contains the proposed study protocol. The benchmark runners, environment lockfile and measured results are pending implementation.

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

On Apple silicon, export a C ABI from an Objective-C Metal and MPS wrapper. For custom Metal kernels, use safe math, precise FP32 functions and the contraction policy defined by the arithmetic contract. Use MPS matrix multiplication if its precision can be established against the contract. Provide a custom FP32 Metal GEMM when the MPS path cannot be qualified. Use native Mojo Metal kernels for the Mojo-specific path. On Linux with a supported NVIDIA GPU, use CUDA kernels plus cuBLAS in the shared library. Comparisons stay within a machine, backend and precision mode. Profiles with failed backend or precision checks produce an explicit skipped record and reason. [Modular GPU hardware compatibility](https://max.modular.com/gpu/hardware-compatibility/), [Apple Metal math modes](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode), [Mojo C FFI](https://mojolang.org/docs/manual/c-ffi/)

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

Use a project-local Pixi installation and locked environments named `cpu`, `metal` and `cuda`. The CPU profile targets Apple silicon macOS and x86-64 Linux. The Metal profile targets Apple silicon macOS. The CUDA profile targets Linux with a compatible NVIDIA GPU. Verify both CPU platform solves before advertising support. Use Mojo 1.3.0 as the initial stable candidate, with MAX 26.8 from the Modular channel (`https://conda.modular.com/max`) in both GPU profiles for `max.gpu.host.DeviceContext`. Lock the corresponding layout package if native kernels import it. Record exact package builds after the environment solve and smoke runs. For Metal, target macOS 15 or later with Xcode 16 or later and the matching Metal tools for the shared build. For CUDA, target NVIDIA driver 580 or later and a pinned CUDA 13.x toolkit compatible with the selected driver and GPU. A nightly comparison gets a separate environment, revision and results directory. [Mojo releases](https://mojolang.org/releases/), [MAX releases](https://max.modular.com/releases/), [MAX GPU runtime](https://max.modular.com/api/mojo/max/gpu/host/device_context/), [GPU prerequisites](https://max.modular.com/gpu/hardware-compatibility/), [Pixi for Mojo](https://mojolang.org/docs/pixi/)

After the code is in version control and a clean-checkout run passes, publish the study revision and add the exact tested commands and prerequisites to the release README. The task names below are the planned interface.

1. Clone the repository and select the published study tag or commit. Install the pinned Pixi launcher under `.study/bin/` using the documented upstream artifact and checksum.
2. Select a profile and run `./.study/bin/pixi install --locked -e <profile>` from the repo root after applying the documented local-cache settings. The checked-in `pixi.toml` and `pixi.lock` will pin the conventional GIL-enabled CPython build, the cgo-enabled Go toolchain, Mojo, MAX in GPU profiles, native libraries, and the C compiler used by cgo and the shared library where packaging permits. Record exact host compiler and SDK builds where a project package is unavailable. Host GPU drivers, SDKs and system frameworks are prerequisites. The setup records their versions and checks compatibility. It does not install them.
3. Use `./.study/bin/pixi run --locked -e <profile> doctor` to check executable paths, versions, available memory, precision settings and device access. Require an actual minimal GPU kernel launch for GPU profiles. Use `fixtures` to generate and checksum inputs, and `verify` to build and run the shared numerical checks.
4. Use `smoke` for a short end-to-end run and `pilot` to check timing and memory headroom. Run `study` with a published preset and seeds. Store each execution in a new directory under `runs/` and record the invocation, lockfile digest and fixture hashes there. Document how to resume a partial session without duplicating trials.
5. Run `report` on a run directory to regenerate summary tables and figures from the raw timings. The completed README will include an example CPU session, one session per verified GPU profile, artifact locations, and troubleshooting for dependency locks, missing GPU access and timeouts.

The launcher, package cache, temporary files and machine-local settings go under `.study/`. Pixi environments go under `.pixi/`, fixtures under `fixtures/generated/`, binaries under `build/` and run outputs under `runs/`. The wrapper sets absolute project-local paths for `PIXI_HOME`, `PIXI_CACHE_DIR`, `MODULAR_CACHE_DIR`, `MODULAR_MAX_CACHE_DIR`, `TMPDIR`, Go’s `GOCACHE` and `GOMODCACHE`, and other runtime caches before installation or execution. Set `PIXI_NO_CONFIG=1` to skip user and system config, keep channels in `pixi.toml`, and use `GOTOOLCHAIN=local`. Invoke every task through `./.study/bin/pixi run --locked -e <profile>` within the wrapper environment. It checks resolved executable paths and keeps downloads out of the timing phase. Publish source, lockfiles, schema, analysis scripts and small representative results. Ignore environment files, caches, binaries and generated fixtures. [Pixi cache settings](https://pixi.prefix.dev/latest/reference/environment_variables/), [MAX cache settings](https://max.modular.com/environment-variables/), [Go toolchain selection](https://go.dev/doc/toolchain)

## Implementation order

1. Validate the isolated CPU toolchains and a minimal Metal GPU kernel. Probe the shared C ABI from all three languages. Check a Linux CUDA host when available.
2. Agree on the arithmetic, fixture and result schemas. Build the reference and three scalar CPU runners. Run the correctness and timing smoke tests.
3. Build the native CPU scaling and shared OpenBLAS configurations. Verify worker counts and compare the effects of threading and vectorisation.
4. Build the shared GPU backend and native Mojo GPU runner. Measure device-resident and end-to-end modes on the same machine. Record Linux CUDA verification when a supported host is available.
5. Freeze the protocol after the pilot. Run the study, generate tables and figures, and reproduce the README instructions from a fresh checkout before publishing. Codex leads implementation and Grok reviews the benchmark code and reproduction workflow.
