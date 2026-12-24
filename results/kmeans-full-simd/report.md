# What was slowing Mojo down?

The [earlier comparison](../kmeans-leaving-python/report.md) fixed the Mojo and Rust SIMD loops at four FP64 lanes, while Numba's compiler chose eight. Mojo SIMD was slower than Rust SIMD at every size, and slower than Numba reassociated at the two larger ones. This follow-up tests whether the lane count explains that. It uses the same single-worker Apple M5, seeds and dataset sizes. All 1,710 trials passed model verification and the 10 ms block floor. The [protocol](../../experiments/kmeans/README.md) defines each configuration.

**The number of lanes was not the cause. Most of the gap came from the cluster totals.** Each iteration also adds every point to the total for its cluster. rustc and Numba vectorise that loop automatically, and Mojo 1.3.0 does not. Writing it with explicit SIMD made the native Mojo program about 8% faster at every size.

Extra time Mojo took, paired by trial. Each cell is the median of the three per-seed medians, with their range in brackets:

| Comparison | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| Mojo SIMD over Rust SIMD | 14.3% (14.1 to 14.3) | 12.0% (11.6 to 12.0) | 12.3% (12.2 to 12.5) |
| Mojo full SIMD over Rust SIMD | 5.2% (5.2 to 5.4) | 3.3% (3.2 to 3.4) | 3.1% (2.7 to 3.2) |
| Mojo SIMD over Numba reassociated | -17.9% (-18.1 to -17.9) | 8.1% (8.1 to 8.2) | 12.9% (12.4 to 13.1) |
| Mojo full SIMD over Numba reassociated | -24.5% (-24.5 to -24.5) | -0.2% (-0.2 to 0.0) | 3.0% (2.9 to 3.6) |

Negative values mean Mojo was faster.

- **Eight lanes** changed Mojo and Rust by about 1% or less at every size.
- **Sixteen lanes** took about 5-8% longer than four in both languages.
- **Calling Mojo full SIMD from Python** took 5% longer than Numba reassociated at 2,048 and 32,768 points, and 25% longer at 128. It needs about 22-25 ms of setup, compared with 150-154 ms for Numba.

Median milliseconds per iteration, with the paired speedup over plain Python in brackets:

| Variant | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| Python scalar | 2.249 (1.0×) | 35.76 (1.0×) | 573.9 (1.0×) |
| Go scalar | 0.03913 (57.2×) | 0.6416 (55.9×) | 10.09 (56.8×) |
| Mojo scalar | 0.02859 (78.5×) | 0.4518 (79.4×) | 7.228 (79.4×) |
| Rust scalar | 0.01701 (131.8×) | 0.2707 (132.0×) | 4.32 (132.6×) |
| Go unrolled | 0.03442 (65.1×) | 0.5538 (64.6×) | 8.761 (65.5×) |
| Rust unrolled | 0.01897 (118.5×) | 0.3014 (118.3×) | 4.814 (118.8×) |
| Mojo SIMD | 0.01195 (187.5×) | 0.1867 (189.9×) | 3.047 (188.2×) |
| Rust SIMD | 0.01046 (214.9×) | 0.1672 (212.9×) | 2.706 (211.2×) |
| Mojo SIMD 8 lanes | 0.01196 (187.7×) | 0.1889 (188.7×) | 3.066 (186.7×) |
| Rust SIMD 8 lanes | 0.01046 (214.7×) | 0.1665 (213.9×) | 2.694 (212.1×) |
| Mojo SIMD 16 lanes | 0.01291 (173.8×) | 0.2001 (178.0×) | 3.235 (176.5×) |
| Rust SIMD 16 lanes | 0.01115 (201.6×) | 0.1758 (202.6×) | 2.838 (202.0×) |
| Mojo full SIMD | 0.01101 (203.7×) | 0.1726 (205.7×) | 2.791 (204.8×) |
| NumPy broadcast | 0.1203 (18.6×) | 1.82 (19.7×) | 53.16 (10.8×) |
| NumPy BLAS | 0.02397 (93.9×) | 0.2092 (170.9×) | 4.037 (142.1×) |
| Numba | 0.02091 (107.2×) | 0.2749 (130.0×) | 4.345 (131.6×) |
| Numba reassociated | 0.01458 (153.9×) | 0.173 (206.5×) | 2.701 (211.2×) |
| Python + Mojo SIMD | 0.01899 (118.4×) | 0.1961 (181.8×) | 3.091 (185.2×) |
| Python + Mojo full SIMD | 0.01814 (123.8×) | 0.1816 (196.9×) | 2.838 (203.0×) |

| Setup time in ms | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| NumPy broadcast | 0.2 | 2.9 | 53.3 |
| NumPy BLAS | 0.1 | 0.3 | 4.3 |
| Numba | 149.5 | 149.8 | 154.5 |
| Numba reassociated | 149.8 | 150.0 | 153.9 |
| Python + Mojo SIMD | 22.1 | 22.2 | 25.4 |
| Python + Mojo full SIMD | 22.0 | 22.3 | 25.1 |

| Iterations to break even | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| Numba instead of NumPy broadcast | 1,502 | 95 | 2 |
| Numba instead of NumPy BLAS | 48,801 | never | never |
| Numba reassociated instead of NumPy broadcast | 1,414 | 89 | 2 |
| Numba reassociated instead of NumPy BLAS | 15,936 | 4,139 | 112 |
| Python + Mojo SIMD instead of NumPy broadcast | 216 | 12 | 0 |
| Python + Mojo SIMD instead of NumPy BLAS | 4,421 | 1,672 | 22 |
| Python + Mojo full SIMD instead of NumPy broadcast | 213 | 12 | 0 |
| Python + Mojo full SIMD instead of NumPy BLAS | 3,764 | 795 | 17 |

These tables come from [`analysis/kmeans_sizes.py`](../../analysis/kmeans_sizes.py) and use medians of the three per-seed medians.

## Limits

- The full SIMD variant was added after inspecting the generated code and timing trial versions on the seed 17 fixtures. It is a tuned kernel, so it shows what Mojo can do on this task when the author writes both loops with SIMD, and not what its compiler does unaided.
- Mojo remains about 3-5% behind Rust SIMD. These runs do not identify the cause.
- No variant uses fused multiply-add. Allowing it could change the results for every compiled language.
- The results cover one worker on one machine, with other desktop applications open.
- Within each seed, all variants produced byte-identical models, except that NumPy BLAS differed within the verified tolerance at 2,048 and 32,768 points.

## Data

| Dataset size | Summary | Raw trials | Metadata |
| --- | --- | --- | --- |
| 128 points | [Summary](points-128/summary.json) | [Trials](points-128/trials.jsonl) | [Metadata](points-128/metadata.json) |
| 2,048 points | [Summary](points-2048/summary.json) | [Trials](points-2048/trials.jsonl) | [Metadata](points-2048/metadata.json) |
| 32,768 points | [Summary](points-32768/summary.json) | [Trials](points-32768/trials.jsonl) | [Metadata](points-32768/metadata.json) |
