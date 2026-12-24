# Apple M5 benchmark results

The release contains 4,200 qualified timing records across fifteen measured runs and 90 Metal diagnostic records. Each benchmark variant ran ten fresh-process blocks for each of three seeds. The runs use the locked toolchains in this repository. See the [reproduction commands](../README.md) for configurations and the [k-means protocol](../experiments/kmeans/README.md) for the clustering experiment.

| Run | Records | Summary | Raw trials |
| --- | ---: | --- | --- |
| MLP shared OpenBLAS training | 270 | [Summary](mlp-openblas-training/summary.json) | [Trials](mlp-openblas-training/trials.jsonl) |
| MLP shared and native Metal training | 120 | [Summary](mlp-metal-training/summary.json) | [Trials](mlp-metal-training/trials.jsonl) |
| MLP native Go and Mojo CPU scaling | 180 | [Summary](mlp-native-scaling/summary.json) | [Trials](mlp-native-scaling/trials.jsonl) |
| MLP shared OpenBLAS inference | 90 | [Summary](mlp-openblas-inference/summary.json) | [Trials](mlp-openblas-inference/trials.jsonl) |
| MLP shared Metal inference | 90 | [Summary](mlp-metal-inference/summary.json) | [Trials](mlp-metal-inference/trials.jsonl) |
| MLP native single-worker comparison | 90 | [Summary](mlp-native-single-worker/summary.json) | [Trials](mlp-native-single-worker/trials.jsonl) |
| MLP shared OpenBLAS control at the same shape | 90 | [Summary](mlp-openblas-small-control/summary.json) | [Trials](mlp-openblas-small-control/trials.jsonl) |
| Native FP64 Lloyd k-means | 150 | [Results](kmeans-native/report.md) | [Trials](kmeans-native/trials.jsonl) |
| Native FP64 Lloyd k-means with Rust | 240 | [Results](kmeans-native-rust/report.md) | [Trials](kmeans-native-rust/trials.jsonl) |
| K-means with NumPy, Numba and Python calling Mojo, three sizes | 1,170 | [Results](kmeans-leaving-python/report.md) | [128](kmeans-leaving-python/points-128/trials.jsonl), [2,048](kmeans-leaving-python/points-2048/trials.jsonl), [32,768](kmeans-leaving-python/points-32768/trials.jsonl) |
| K-means with wider and fuller SIMD, three sizes | 1,710 | [Results](kmeans-full-simd/report.md) | [128](kmeans-full-simd/points-128/trials.jsonl), [2,048](kmeans-full-simd/points-2048/trials.jsonl), [32,768](kmeans-full-simd/points-32768/trials.jsonl) |
| Metal dense-forward and staging diagnostic | 90 | [Phase timings](metal-phase-diagnostic/summary.md) | [Trials](metal-phase-diagnostic/trials.jsonl) |

Each study directory includes its original run metadata and named configuration. MLP verification files record the independent numerical checks. For k-means, each trial records the verified objective and model hash. The runs were collected from working-tree source snapshots. The recorded Git revision identifies their common base commit, and the source hashes identify the code used at collection. The later reporting option for the native MLP block floor accounts for the harness hash difference between the earlier and later MLP cohorts.

The run with Rust was collected later, after the lockfile gained a separate `rust` environment. The `cpu` and `metal` environments did not change, but the lockfile digest in its metadata differs from the other runs, which match the lockfile at commit `f67ceef`. The k-means harness and protocol were edited after collection so that reports list every recorded variant on any host and the README documents the vectorisation check. Their recorded hashes therefore differ from the checked-in files. The driver source files are unchanged.

The three runs with NumPy, Numba and Python calling Mojo were collected after the lockfile gained a separate `numba` environment. The other environments did not change. [Their results page](kmeans-leaving-python/report.md) lists the runs that were left out and why. The follow-up with wider and fuller SIMD changed the Mojo and Rust driver sources, so the source hashes in the earlier k-means runs identify the versions at their own commits.

Regenerate summaries and figures into your own run directories. The checked-in results are the selected completed runs and standalone diagnostic. Local pilots, generated fixtures and model binaries are excluded.
