# Lloyd k-means native CPU study

**Hypothesis:** on this workload, compiled Go, Mojo and Rust execute the training loops substantially faster than CPython. Mojo's explicit SIMD distance calculation may improve on Go's manually unrolled distance calculation.

Train 24 centroids on a fixed 2,048 × 32 FP64 fixture. The generator draws points from overlapping synthetic groups and selects starting centroids from the points. Each Lloyd iteration computes every point-to-centroid squared Euclidean distance, assigns each point to its nearest centroid, accumulates cluster sums and updates the centroids. Keep the lower centroid index on equal distances and retain the previous centroid for an empty cluster. Run a fixed number of updates, with the same initial centroids and point order for all drivers.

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

No driver delegates the timed work to a numerical library. Point and centroid layouts are row-major in the fixture. The Go, Mojo and Rust scalar configurations use matched increasing-dimension reductions. The four-lane variants have matching reduction order. "Scalar" and "unrolled" describe the source code, not the instructions: compilers may vectorise either. Mojo and Rust both target the host CPU, and no driver uses fused multiply-add. All configurations perform a single-worker assignment and update. Compiler SIMD decisions and differences in implementation do not establish an inherent language ranking.

The independent NumPy reference verifies assignments, centroids and the training objective. Every measured process exports its final model after the timed region. Verify that model against the reference. Randomise variant order within each trial block and use ten fresh-process blocks per seed. Use seeds 17, 29 and 41. Pilot the fixed iteration count and require at least 10 ms per qualifying timing block. Report the scalar and tuned variants as distinct rows against the same Python baseline. Shared OpenBLAS and Metal experiments in the main study provide context for applications that delegate numerical work.

## Rust and automatic vectorisation

At `opt-level=3`, rustc 1.100.1 vectorises the subtractions and multiplications in the Rust scalar loop while keeping the additions in order. Mojo 1.3.0 compiles its scalar loop to scalar instructions. The Rust scalar row therefore includes a compiler optimisation that the Mojo scalar row does not. The same optimisation makes a poor choice on the Rust unrolled loop, which ends up with ordered scalar additions. Building `rust_driver.rs` with `-C no-vectorize-loops` removes both effects. Compare Rust SIMD with Mojo SIMD for the closest match in generated code.

Rust has its own locked `rust` environment because the Rust and Mojo packages both install `lib/libLLVM.dylib`.

## Reproduce the comparison

Run from the repository root in the locked CPU environment. The 32-iteration pilot put the fastest Mojo SIMD block below 10 ms on the M5. The second pilot checks the resulting 80-iteration schedule. For the recorded study, both warm-up iterations happen on an independent copy of the initial centroids before the timed fit starts.

```sh
./scripts/study-env install --locked -e cpu
./scripts/study-env install --locked -e rust
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py pilot --iterations 80 --seeds 17
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py study --iterations 80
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
