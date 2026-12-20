# Native Lloyd k-means results

Single-worker Apple M5, 2,048 points, 24 centroids, 32 features, and 80 iterations per trial. All 150 trials passed model verification and the 10 ms block floor.

| Variant | Median ms per iteration | Paired speedup vs Python |
| --- | ---: | ---: |
| Python scalar | 36.398 | 1.00× |
| Go scalar | 0.649 | 56.20× |
| Mojo scalar | 0.455 | 79.88× |
| Go unrolled | 0.561 | 64.98× |
| Mojo SIMD | 0.190 | 191.60× |
