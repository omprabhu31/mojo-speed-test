# Lloyd k-means native CPU study

**Hypothesis:** on this workload, compiled Go, Mojo and Rust execute the training loops substantially faster than CPython. Mojo's explicit SIMD distance calculation may improve on Go's manually unrolled distance calculation.

Train 24 centroids on a fixed 2,048 × 32 FP64 fixture by default. The generator draws points from overlapping synthetic groups and selects starting centroids from the points. Each Lloyd iteration computes every point-to-centroid squared Euclidean distance, assigns each point to its nearest centroid, accumulates cluster sums and updates the centroids. Keep the lower centroid index on equal distances and retain the previous centroid for an empty cluster. Run a fixed number of updates, with the same initial centroids and point order for all drivers.

| Configuration | Distance loop |
| --- | --- |
| Python scalar | Standard CPython double-precision floats and a direct loop |
| Go scalar | Compiled FP64 loop with one accumulator |
| Mojo scalar | Compiled FP64 loop with one accumulator |
| Rust scalar | Compiled FP64 loop with one accumulator |
| Go unrolled | Four interleaved FP64 accumulators |
| Rust unrolled | Four interleaved FP64 accumulators in portable Rust |
| Mojo SIMD | Four FP64 lanes with a horizontal reduction |
| Rust SIMD | Four FP64 lanes in two NEON registers, using `std::arch` intrinsics (arm64 only) |
| Mojo and Rust SIMD 8 lanes | The same loops with eight lanes |
| Mojo and Rust SIMD 16 lanes | The same loops with sixteen lanes |
| Mojo full SIMD | Mojo SIMD, with four lanes in the cluster totals as well |

No driver in this table delegates the timed work to a numerical library. Point and centroid layouts are row-major in the fixture. The Go, Mojo and Rust scalar configurations use matched increasing-dimension reductions. Variants with the same number of lanes have matching reduction order. "Scalar" and "unrolled" describe the source code, not the instructions: compilers may vectorise either. Mojo and Rust both target the host CPU, and no driver uses fused multiply-add. All configurations perform a single-worker assignment and update. Compiler SIMD decisions and differences in implementation do not establish an inherent language ranking.

The independent NumPy reference verifies assignments, centroids and the training objective. Every measured process exports its final model after the timed region. Verify that model against the reference. Randomise variant order within each trial block and use ten fresh-process blocks per seed. Use seeds 17, 29 and 41. Pilot the fixed iteration count and require at least 10 ms per qualifying timing block. Report the scalar and tuned variants as distinct rows against the same Python baseline. Shared OpenBLAS and Metal experiments in the main study provide context for applications that delegate numerical work.

## When is it worth leaving Python?

These configurations keep one Python program and replace only the assignment step, which labels the points and accumulates the cluster sums. They share the training loop, NumPy arrays and centroid update in `accelerated_driver.py`.

| Configuration | Assignment step |
| --- | --- |
| NumPy broadcast | Direct translation of the distance formula with array broadcasting |
| NumPy BLAS | Expanded square, so that OpenBLAS matrix multiplication computes the scores and cluster sums |
| Numba | The plain Python loops with `numba.njit` and strict arithmetic |
| Numba reassociated | The same loops, allowing reordered additions (`reassoc`, `nsz`) but not fused multiply-add |
| Python + Mojo SIMD | The native Mojo SIMD kernel, compiled ahead of time as a Python extension and called once per iteration |
| Python + Mojo full SIMD | The native Mojo full SIMD kernel, called in the same way |

All use one worker, with OpenBLAS and Numba limited to one thread. NumPy BLAS and Numba reassociated change the order of floating-point operations, and OpenBLAS chooses its own instructions, so they must match the reference within the same tolerances but need not be byte-identical. NumPy BLAS was chosen as the faster of the formulations tried before the study. The broadcast version shows the cost of the direct approach.

Run three dataset sizes with the same number of point visits per timed block: 128 points for 1,280 iterations, 2,048 for 80 and 32,768 for 5. Small datasets expose the cost of crossing from Python into compiled code, and large ones expose memory behaviour. Compare variants within a size.

Two one-off costs are recorded outside the timed block. `prepare_ns` covers importing Numba or the Mojo extension and one untimed iteration, which includes Numba's compilation without its on-disk cache. `process_ns` is the whole process, including warm-up. Mojo, Go and Rust compile before the trials, so their compilation is in neither figure.

The size report turns setup time into a break-even point: the extra `prepare_ns` of the replacement over the NumPy baseline, divided by the time it saves per iteration, using medians of the per-seed medians. It is "never" when the replacement is not faster, and zero when the replacement is already ahead after setup, which includes one iteration of each. Warm-up iterations and the import of NumPy itself are left out because both sides pay for them.

The Mojo extension reads and writes raw memory, so it checks the shape, dtype, contiguity, alignment and writability of every array on every call. That cost is inside the timed block. After a pilot or study has built the extension, test it with:

```sh
./scripts/study-env run --locked -e cpu env PYTHONPATH=build/kmeans python experiments/kmeans/test_kmeans_step.py
```

Numba has its own locked `numba` environment with the same Python and NumPy versions as `cpu`.

## Rust and automatic vectorisation

At `opt-level=3`, rustc 1.100.1 vectorises the subtractions and multiplications in the Rust scalar loop while keeping the additions in order. Mojo 1.3.0 compiles its scalar loop to scalar instructions. The Rust scalar row therefore includes a compiler optimisation that the Mojo scalar row does not. The same optimisation makes a poor choice on the Rust unrolled loop, which ends up with ordered scalar additions. Building `rust_driver.rs` with `-C no-vectorize-loops` removes both effects. Compare Rust SIMD with Mojo SIMD for the closest match in generated code.

Rust has its own locked `rust` environment because the Rust and Mojo packages both install `lib/libLLVM.dylib`.

## SIMD width and cluster totals

The [first comparison with Numba](../../results/kmeans-leaving-python/report.md) fixed Mojo and Rust at four lanes, while Numba's compiler was free to choose. Its generated code for the reassociated variant uses eight lanes for the distances. The variants with 8 and 16 lanes test whether the width explains the difference.

Each iteration also adds every point to its cluster total. These are independent additions, so vectorising them does not change the result. rustc and Numba vectorise that loop automatically, and Mojo 1.3.0 leaves it scalar. "Mojo full SIMD" writes it with explicit SIMD. The other Mojo variants keep the scalar loop, so their difference isolates this step.

This variant was added after inspecting the generated code and timing trial versions on the seed 17 fixtures. Rewriting the distance loop's counter and its final reduction gave no clear benefit in those trials, so neither change is included. Rust's `algebraic_add` was left out because it also permits fused multiply-add, which rustc then used.

## Reproduce the comparison

Run from the repository root in the locked CPU environment. The 32-iteration pilot put the fastest Mojo SIMD block below 10 ms on the M5. The second pilot checks the resulting 80-iteration schedule. For the recorded study, both warm-up iterations happen on an independent copy of the initial centroids before the timed fit starts.

```sh
./scripts/study-env install --locked -e cpu
./scripts/study-env install --locked -e rust
./scripts/study-env install --locked -e numba
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py pilot --iterations 80 --seeds 17
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py study --iterations 80
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py study --points 128 --iterations 1280
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py study --points 32768 --iterations 5
```

Compare the three sizes, with setup times and break-even points, by passing the printed run directories to the size report:

```sh
./scripts/study-env run --locked -e cpu python analysis/kmeans_sizes.py RUN_128 RUN_2048 RUN_32768
```

To repeat the automatic vectorisation check after a pilot or study, build the Rust driver with loop vectorisation off and time both binaries on a fixture from that run. Set `RUN` to the printed run directory. These single blocks are diagnostic and stay out of the reported results.

```sh
./scripts/study-env run --locked -e cpu bash -c '.pixi/envs/rust/bin/rustc --edition 2024 -C opt-level=3 -C codegen-units=1 -C target-cpu=native -C no-vectorize-loops -C linker="$CC" experiments/kmeans/rust_driver.rs -o build/kmeans/rust-no-vectorize'
for mode in scalar unroll simd; do
  for binary in rust rust-no-vectorize; do
    echo "$binary $mode $(build/kmeans/$binary "$RUN/fixture-17.bin" .study/tmp/model.bin 80 2 $mode)"
  done
done
```

Each invocation prints a distinct run directory. It contains the input fixtures, their hashes in the trial records, the input and toolchain configuration, trial-level objective and model hashes, and per-seed timing and speedup summaries.
