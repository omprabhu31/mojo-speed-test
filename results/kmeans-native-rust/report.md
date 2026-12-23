# Native Lloyd k-means results with Rust

Single-worker Apple M5, 2,048 points, 24 centroids, 32 features, and 80 iterations per trial. All 240 trials passed model verification and the 10 ms block floor. For each seed, all eight variants produced byte-identical models. Every language was measured again in this session, so compare rows within this table and not with the [earlier three-language run](../kmeans-native/report.md).

| Variant | Median ms per iteration | Paired speedup vs Python |
| --- | ---: | ---: |
| Python scalar | 37.701 | 1.00× |
| Go scalar | 0.678 | 57.49× |
| Mojo scalar | 0.469 | 80.64× |
| Rust scalar | 0.278 | 135.09× |
| Go unrolled | 0.579 | 65.70× |
| Rust unrolled | 0.309 | 121.66× |
| Mojo SIMD | 0.195 | 192.31× |
| Rust SIMD | 0.170 | 218.17× |

Both columns are medians of the three per-seed medians. Paired by trial, Rust ran faster than Mojo by 1.67× (1.66-1.68×) for the scalar loops and 1.13× (1.12-1.13×) for explicit SIMD, with the range across seeds in brackets.

The scalar gap includes a compiler difference: rustc vectorises part of its scalar loop and Mojo does not. The [diagnostic log](vectorisation-diagnostic.log) times the default Rust build (`default`), a build with `-C no-vectorize-loops` (`novec`) and Mojo, in nanoseconds per 80-iteration block. See the [protocol](../../experiments/kmeans/README.md) for the explanation. The host was running other desktop applications during collection.
