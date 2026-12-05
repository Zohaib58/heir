# Public-API (pre-compiled-region) trace summaries — derived 2026-12-04

Source traces:
benchmark-results/cross-v3-tpu-profiles/rotation-init-ab-v2/<model>-xprof.tar.gz
(baseline variant, "warm" capture = one full warm public-API inference; Sep 7-8
2026; jax 0.6.2, libtpu 0.0.17, generated Python unpatched, CD2 params). Also:
latency-decomposition-collected/.../xprof/early (Sep 5, AlexNet-Tiny 8K, same
path).

api_trace.py counts XLA module executions on /device:TPU:0 and the union of
their intervals (TPU busy time). api\_<model>.result.json is the run's own
result.json.

| config           | warm compute (capture) | XLA executions |  TPU busy | busy/wall | HE calls |
| ---------------- | ---------------------: | -------------: | --------: | --------: | -------: |
| AlexNet-Tiny 8K  |                7670 ms |        111,008 |  600.0 ms |      7.8% |     1045 |
| AlexNet-Tiny 16K |                9159 ms |        111,008 |  868.5 ms |      9.5% |     1045 |
| LeNet 8K         |               14765 ms |        213,701 | 1233.2 ms |      8.4% |     3345 |
| LeNet 16K        |               16800 ms |        213,701 | 1818.0 ms |     10.8% |     3345 |

<!-- mdformat global-off -->
