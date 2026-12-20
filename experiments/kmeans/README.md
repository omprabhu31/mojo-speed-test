# Lloyd k-means native CPU study

**Hypothesis:** on this workload, compiled Go and Mojo execute the training loops substantially faster than CPython. Mojo's explicit SIMD distance calculation may improve on Go's manually unrolled distance calculation.

Train 24 centroids on a fixed 2,048 × 32 FP64 fixture. The generator draws points from overlapping synthetic groups and selects starting centroids from the points. Each Lloyd iteration computes every point-to-centroid squared Euclidean distance, assigns each point to its nearest centroid, accumulates cluster sums and updates the centroids. Keep the lower centroid index on equal distances and retain the previous centroid for an empty cluster. Run a fixed number of updates, with the same initial centroids and point order for all drivers.

| Configuration | Distance loop |
| --- | --- |
| Python scalar | Standard CPython double-precision floats and a direct loop |
| Go scalar | Compiled FP64 loop with one accumulator |
| Mojo scalar | Compiled FP64 loop with one accumulator |
| Go unrolled | Four interleaved FP64 accumulators |
| Mojo SIMD | Four FP64 lanes with a horizontal reduction |

No driver delegates the timed work to a numerical library. Point and centroid layouts are row-major in the fixture. The Go and Mojo scalar configurations use matched increasing-dimension reductions. The four-lane variants have matching reduction order. All configurations perform a single-worker assignment and update. Compiler SIMD decisions and differences in implementation do not establish an inherent language ranking.

The independent NumPy reference verifies assignments, centroids and the training objective. Every measured process exports its final model after the timed region. Verify that model against the reference. Randomise variant order within each trial block and use ten fresh-process blocks per seed. Use seeds 17, 29 and 41. Pilot the fixed iteration count and require at least 10 ms per qualifying timing block. Report the scalar and tuned variants as distinct rows against the same Python baseline. Shared OpenBLAS and Metal experiments in the main study provide context for applications that delegate numerical work.

## Reproduce the comparison

Run from the repository root in the locked CPU environment. The 32-iteration pilot put the fastest Mojo SIMD block below 10 ms on the M5. The second pilot checks the resulting 80-iteration schedule. For the recorded study, both warm-up iterations happen on an independent copy of the initial centroids before the timed fit starts.

```sh
./scripts/study-env install --locked -e cpu
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py pilot --iterations 80 --seeds 17
./scripts/study-env run --locked -e cpu python experiments/kmeans/benchmark.py study --iterations 80
```

Each invocation prints a distinct run directory. It contains the input fixtures, their hashes in the trial records, the input and toolchain configuration, trial-level objective and model hashes, and per-seed timing and speedup summaries.
