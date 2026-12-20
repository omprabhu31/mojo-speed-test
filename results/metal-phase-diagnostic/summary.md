# Metal phase diagnostic

Apple M5. Each row summarises 30 separately synchronised command buffers. The copies stage 128 KiB on unified memory, and the forward pass uses batch 64 and width 512. Run the [diagnostic commands](../../README.md#metal-phase-diagnostic) to reproduce these measurements.

| Phase | Host submit µs | Wall µs | GPU µs |
| --- | ---: | ---: | ---: |
| shared_to_private | 6.00 | 206.50 | 4.42 |
| dense_forward | 5.00 | 525.00 | 292.40 |
| private_to_shared | 7.50 | 222.50 | 4.56 |
