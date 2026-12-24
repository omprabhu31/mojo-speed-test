# When is it worth leaving Python?

Single-worker Apple M5, FP64 Lloyd k-means with 24 centroids and 32 features, at three dataset sizes with the same number of point visits per timed block. All 1,170 trials passed model verification and the 10 ms block floor. Every variant was measured again in these runs, so compare within this page and not with the earlier k-means results. The [protocol](../../experiments/kmeans/README.md) defines each configuration.

On this task you need to leave plain Python loops, but not Python itself:

- **Better NumPy comes first.** Expressing the work as matrix multiplication is 5.0×, 8.8× and 13.6× faster than direct broadcasting at 128, 2,048 and 32,768 points.
- **Numba suits long jobs.** With reordered additions allowed, it takes 39% longer than native Rust SIMD at 128 points, 3% longer at 2,048 and is level at 32,768. It spends about 155 ms on import and compilation first.
- **Calling Mojo from Python suits one slow function.** It takes 1% longer than native Mojo SIMD at 32,768 points, 4% longer at 2,048 and 59% longer at 128. Setup takes about 23 ms.
- **Fully native code pays off for small, frequent calls**, where crossing from Python costs the most.

Median milliseconds per iteration, with the paired speedup over plain Python in brackets:

| Variant | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| Python scalar | 2.358 (1.0×) | 38.51 (1.0×) | 577.8 (1.0×) |
| Go scalar | 0.03939 (59.2×) | 0.6427 (58.1×) | 10.11 (56.7×) |
| Mojo scalar | 0.02879 (80.5×) | 0.4515 (84.3×) | 7.208 (79.5×) |
| Rust scalar | 0.01707 (133.7×) | 0.2724 (139.5×) | 4.34 (131.8×) |
| Go unrolled | 0.03439 (66.1×) | 0.5634 (66.6×) | 8.841 (65.6×) |
| Rust unrolled | 0.019 (120.1×) | 0.3075 (125.2×) | 4.845 (118.7×) |
| Mojo SIMD | 0.01195 (191.3×) | 0.2018 (194.5×) | 3.066 (187.3×) |
| Rust SIMD | 0.01051 (215.0×) | 0.1777 (220.3×) | 2.744 (209.2×) |
| NumPy broadcast | 0.1206 (19.0×) | 1.836 (19.9×) | 56.08 (10.4×) |
| NumPy BLAS | 0.02405 (94.6×) | 0.2103 (179.2×) | 4.085 (141.0×) |
| Numba | 0.02109 (108.7×) | 0.2822 (138.0×) | 4.338 (131.7×) |
| Numba reassociated | 0.01465 (157.5×) | 0.1737 (217.8×) | 2.709 (211.5×) |
| Python + Mojo SIMD | 0.01908 (119.3×) | 0.2036 (188.7×) | 3.101 (182.9×) |

| Setup time in ms | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| NumPy broadcast | 0.2 | 3.0 | 57.6 |
| NumPy BLAS | 0.1 | 0.4 | 4.4 |
| Numba | 155.3 | 156.9 | 159.2 |
| Numba reassociated | 153.0 | 153.8 | 154.7 |
| Python + Mojo SIMD | 23.0 | 23.0 | 25.9 |

| Iterations to break even | 128 points | 2,048 points | 32,768 points |
| --- | ---: | ---: | ---: |
| Numba instead of NumPy broadcast | 1,559 | 99 | 2 |
| Numba instead of NumPy BLAS | 52,333 | never | never |
| Numba reassociated instead of NumPy broadcast | 1,442 | 91 | 2 |
| Numba reassociated instead of NumPy BLAS | 16,268 | 4,198 | 109 |
| Python + Mojo SIMD instead of NumPy broadcast | 224 | 12 | 0 |
| Python + Mojo SIMD instead of NumPy BLAS | 4,616 | 3,361 | 22 |

These tables come from [`analysis/kmeans_sizes.py`](../../analysis/kmeans_sizes.py) and use medians of the three per-seed medians. The percentages above are paired by trial. Setup time covers imports and one untimed iteration, and excludes compiling the Mojo extension.

## Limits

- **This does not rank Numba above Mojo.** The Mojo and Rust SIMD kernels are fixed at four FP64 lanes, while Numba's compiler could reorder and widen its additions. A [follow-up study](../kmeans-full-simd/report.md) found that the lane count was not the cause. Most of the gap came from cluster totals that Mojo's compiler did not vectorise.
- K-means reduces largely to matrix multiplication, which suits NumPy and OpenBLAS. Tasks with more branching may not.
- The results cover one worker on one machine, with other desktop applications open.
- Within each seed, all variants produced byte-identical models, except that NumPy BLAS differed within the verified tolerance at 2,048 and 32,768 points.

## Runs left out

- One run at each size was replaced because the Mojo extension then gained safety checks on its input arrays. The checks add under a microsecond per call.
- The next 32,768-point run was replaced because a game was running on the same machine. Plain Python was 11-32% slower than in the published run, depending on the seed. The speedups and rankings above come only from the repeat, collected after the game closed.

## Data

| Dataset size | Summary | Raw trials | Metadata |
| --- | --- | --- | --- |
| 128 points | [Summary](points-128/summary.json) | [Trials](points-128/trials.jsonl) | [Metadata](points-128/metadata.json) |
| 2,048 points | [Summary](points-2048/summary.json) | [Trials](points-2048/trials.jsonl) | [Metadata](points-2048/metadata.json) |
| 32,768 points | [Summary](points-32768/summary.json) | [Trials](points-32768/trials.jsonl) | [Metadata](points-32768/metadata.json) |
