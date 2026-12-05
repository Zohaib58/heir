| model      | variant | segs | prep compile s | sum seg compile s | max seg compile s | raw median ms | c2c median ms | peak RSS GiB (timing run) | correctness                                                                                                              |
| ---------- | ------- | ---- | -------------- | ----------------- | ----------------- | ------------- | ------------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| lenet8k    | orig    | 1    | 1404           | -                 | -                 | 42.10         | 161.9         | 111.2                     | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 9.023892744153272e-13, "relative_error":  |
| lenet8k    | full    | 1    | 1448           | 1381              | 1381              | 42.09         | 162.2         | 111.1                     | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 3.943512183468556e-13, "relative_error":  |
| lenet8k    | layer   | 4    | 1362           | 1298              | 848               | 40.79         | 161.1         | 52.2                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 5.044853423896711e-13, "relative_error":  |
| lenet8k    | ops128  | 28   | 874            | 808               | 101               | 36.42         | 154.4         | 22.7                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 4.547473508864641e-13, "relative_error":  |
| lenet8k    | ops32   | 107  | 793            | 724               | 39                | 43.21         | 159.5         | 28.3                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 7.460698725481052e-13, "relative_error":  |
| lenet8k    | ops8    | 420  | 905            | 830               | 15                | 39.96         | 159.5         | 31.1                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 6.666889262874065e-13, "relative_error":  |
| alexnet16k | orig    | 1    | 549            | -                 | -                 | 37.57         | 287.3         | 41.5                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.1141385591884045e-09, "relative_error": |
| alexnet16k | full    | 1    | 587            | 544               | 544               | 37.57         | 282.0         | 41.4                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.114140335545244e-09, "relative_error":  |
| alexnet16k | layer   | 4    | 552            | 510               | 228               | 36.21         | 280.6         | 18.5                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.1141128020142332e-09, "relative_error": |
| alexnet16k | ops128  | 11   | 500            | 458               | 77                | 33.55         | 277.9         | 18.7                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.1141483291510212e-09, "relative_error": |
| alexnet16k | ops32   | 35   | 549            | 502               | 45                | 34.39         | 271.3         | 23.5                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.1141505495970705e-09, "relative_error": |
| alexnet16k | ops8    | 132  | 666            | 616               | 20                | 34.73         | 286.8         | 27.4                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.1141771949496615e-09, "relative_error": |
| alexnet16k | ops1    | 1045 | 1013           | 951               | 10                | 42.82         | 295.5         | 36.7                      | {"correctness": {"passed": true, "finite": true, "nonzero": true, "max_error": 1.1140652844687793e-09, "relative_error": |

Bit-exact verify (chain vs original compiled region, same inputs):

- alexnet16k-full-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  48.5 GiB
- alexnet16k-layer-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  47.7 GiB
- alexnet16k-ops1-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  70.7 GiB
- alexnet16k-ops128-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  50.0 GiB
- alexnet16k-ops32-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  56.0 GiB
- alexnet16k-ops8-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  60.9 GiB
- lenet8k-layer-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  118.9 GiB
- lenet8k-ops128-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  123.5 GiB
- lenet8k-ops32-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS
  130.6 GiB
- lenet8k-ops8-verify: {'bit_exact': True, 'per_output': \[True\]} peakRSS 135.0
  GiB

Notes (measured on tpu-vm-C, 2026-12-03, jax 0.6.2 / libtpu 0.0.17, CROSS
f6286f4 bundle, 1 image, 1 chip per job):

- Raw ms = median of 10 warm calls of the compiled region (or segment chain).
  Spread (max−min) ≤0.5 ms in every row, ≤0.1 ms in most.
- 8 jobs ran concurrently on one 180-core host (one per chip), so compile
  seconds and host RSS share CPU/RAM with neighbours. Compare compile times as
  rough, not exact.
- Peak RSS is the whole process (keygen, preprocessing and compile). Verify runs
  also compile the original region, so their RSS is higher.
- full == orig in time and output, which validates the splitter (control).
- All 23 jobs rc=0; all granularities pass the harness correctness check; all 10
  verify runs are bit-exact against the single-region executable.
- Raw data: tpu-vm-C/{results,gran,mem,logs,xprof}. XProf traces:
  orig/layer/ops32 for both models (not yet analysed).

## Phase breakdown (website definitions; phase 1 runs)

### Online phase breakdown (ms, medians of 10; stages timed independently, not additive)

| Model      | Split  |  Pack | Encode+Encrypt | Raw compute | Decrypt | Extract | Client-to-client |
| ---------- | ------ | ----: | -------------: | ----------: | ------: | ------: | ---------------: |
| alexnet16k | orig   | 2.409 |         186.21 |       37.57 |   58.42 |   1.523 |            287.3 |
| alexnet16k | full   | 2.503 |         176.61 |       37.57 |   58.55 |   1.499 |            282.0 |
| alexnet16k | layer  | 2.404 |         186.60 |       36.21 |   59.50 |   1.560 |            280.6 |
| alexnet16k | ops128 | 2.371 |         183.73 |       33.55 |   56.52 |   1.487 |            277.9 |
| alexnet16k | ops32  | 2.505 |         176.44 |       34.39 |   56.56 |   1.497 |            271.3 |
| alexnet16k | ops8   | 2.455 |         189.96 |       34.73 |   57.04 |   1.482 |            286.8 |
| alexnet16k | ops1   | 2.359 |         187.67 |       42.82 |   56.43 |   1.472 |            295.5 |
| lenet8k    | orig   | 1.155 |          87.74 |       42.10 |   28.75 |   0.779 |            161.9 |
| lenet8k    | full   | 1.185 |          88.49 |       42.09 |   28.29 |   0.810 |            162.2 |
| lenet8k    | layer  | 1.161 |          89.93 |       40.79 |   29.10 |   0.804 |            161.1 |
| lenet8k    | ops128 | 1.133 |          88.82 |       36.42 |   26.86 |   0.777 |            154.4 |
| lenet8k    | ops32  | 1.149 |          87.71 |       43.21 |   27.30 |   0.781 |            159.5 |
| lenet8k    | ops8   | 1.167 |          88.13 |       39.96 |   27.09 |   0.757 |            159.5 |

### Offline phase breakdown (s, one sample each)

| Model      | Split  | Gen ctx (ms) | PKE keygen | Eval keygen | Eval-key layout | Configure ctx | Crypto init | Preprocessing | Prep/compile | of which XLA lower+compile | Setup total |
| ---------- | ------ | -----------: | ---------: | ----------: | --------------: | ------------: | ----------: | ------------: | -----------: | -------------------------: | ----------: |
| alexnet16k | orig   |        0.033 |       3.09 |        0.54 |            0.21 |         44.81 |        48.6 |          44.2 |          549 |                          - |         641 |
| alexnet16k | full   |        0.034 |       2.57 |        0.55 |            0.20 |         45.93 |        49.3 |          44.3 |          587 |                        567 |         681 |
| alexnet16k | layer  |        0.044 |       2.57 |        0.55 |            0.22 |         45.68 |        49.0 |          43.8 |          552 |                        533 |         645 |
| alexnet16k | ops128 |        0.032 |       2.57 |        0.54 |            0.19 |         44.71 |        48.0 |          43.8 |          500 |                        482 |         592 |
| alexnet16k | ops32  |        0.030 |       2.55 |        0.54 |            0.19 |         45.10 |        48.4 |          44.0 |          549 |                        529 |         641 |
| alexnet16k | ops8   |        0.029 |       2.54 |        0.55 |            0.21 |         45.94 |        49.2 |          44.5 |          666 |                        645 |         760 |
| alexnet16k | ops1   |        0.036 |       3.19 |        0.63 |            0.24 |         45.90 |        49.9 |          44.1 |         1013 |                        991 |        1107 |
| lenet8k    | orig   |        0.036 |       1.79 |        0.26 |            0.13 |         43.35 |        45.5 |          74.3 |         1404 |                          - |        1524 |
| lenet8k    | full   |        0.058 |       1.78 |        0.27 |            0.13 |         41.82 |        44.0 |          74.4 |         1448 |                       1430 |        1566 |
| lenet8k    | layer  |        0.031 |       1.24 |        0.27 |            0.13 |         42.51 |        44.2 |          74.0 |         1362 |                       1345 |        1480 |
| lenet8k    | ops128 |        0.034 |       1.23 |        0.27 |            0.13 |         42.99 |        44.6 |          74.4 |          874 |                        856 |         993 |
| lenet8k    | ops32  |        0.030 |       1.24 |        0.27 |            0.13 |         42.11 |        43.8 |          76.5 |          793 |                        776 |         914 |
| lenet8k    | ops8   |        0.048 |       1.25 |        0.28 |            0.15 |         44.42 |        46.1 |          74.9 |          905 |                        888 |        1026 |

Note: configure_crypto_context is 42–46 s here versus 4.1–6.4 s on the website
(Nov 22). Suspected cause is 8 concurrent jobs on one host; not yet confirmed.

<!-- mdformat global-off -->
