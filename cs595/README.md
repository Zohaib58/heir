# Scalable Homomorphic AI Inference on Google TPUs

CS595 – Scalable Computing for AI, course project. Student: Zohaib Azam.

This branch (`cs595-course-project`) of a HEIR fork contains the project's
compiler changes, benchmark and validation harness, analysis scripts, result
summaries and figures. It is based on `optimize/jax-backend-optimizations`, and
that branch's history is kept as-is. The project work sits on top of it in
separate commits.

- [1. What the project does](#1-what-the-project-does)
- [2. Repository map: which files implement what](#2-repository-map-which-files-implement-what)
- [3. Results and analysis (report sections)](#3-results-and-analysis-report-sections)
- [4. Mapping: results → report tables and figures](#4-mapping-results--report-tables-and-figures)
- [5. How to reproduce](#5-how-to-reproduce)
- [6. Which experiments need TPU hardware](#6-which-experiments-need-tpu-hardware)
- [7. Omitted artifacts](#7-omitted-artifacts)
- [8. Limitations and caveats](#8-limitations-and-caveats)

______________________________________________________________________

## 1. What the project does

[HEIR](https://github.com/google/heir) is an MLIR compiler for fully homomorphic
encryption (FHE). Its `jaxiteword` backend emits Python that runs CKKS programs
on TPUs through the CROSS/Jaxite JAX libraries. The project compiles two
encrypted CNNs, **AlexNet-Tiny** (CIFAR-10) and **LeNet** (MNIST), at three ring
degrees (N = 8K, 16K, 32K), and makes their encrypted inference fast on one TPU
v6e chip and scalable across 8.

Starting point: the generated program called the CROSS public API one HE
operation at a time. Each inference was thousands of Python calls, each
launching small JAX computations. That took **8.09 s** for AlexNet-Tiny 8K, and
the TPU was idle about 90% of the time. The project changed four things:

1. **HEIR–CROSS integration.** A JaxiteWord compilation target, crypto-context
   configuration, level-aware encoding (encode at the level the ciphertext is
   at, so no extra rescales), float64 client buffers, and round-trip-exact float
   literals.

1. **`OutlineCompiledRegions`.** A new MLIR pass that moves the whole
   server-side HE computation into one `jaxiteword.compiled_region` op.

1. **Emitter and raw-array execution.** The emitter lowers that region to a
   single `jax.jit`-compiled function over raw `uint32` arrays, with no Python
   ciphertext objects inside. A *prepared* runtime encodes plaintext weights and
   lays out keys once, offline. Each request then makes a single device call.

1. **Multi-chip serving.** The emitted `_DataParallelPlan` splits a batch of
   independent encrypted requests across TPU chips.

   - **Across chips:** `jax.shard_map` over a 1-D device mesh runs one copy of
     the compiled program on each chip, each on its own slice of the batch. This
     is the actual multi-device implementation.
   - **Within a chip:** by default, `jax.lax.map` evaluates the chip's local
     requests one after another inside one compiled call.
   - **Optional variant:**
     [`analysis/patch_program.py`](analysis/patch_program.py) `--vmap` rewrites
     the generated program to use `jax.vmap` instead, which batches the chip's
     local requests into one vectorized computation.

   The layout is "pmap-style" (one program instance per device, data split along
   the batch), but that describes the distribution pattern only. HEIR's plan
   does not call the legacy `jax.pmap` API. (The Native CROSS baseline does: its
   own `Mapping` class in CROSS uses `jax.pmap`.)

**Results** (measured unless marked):

- AlexNet-Tiny 8K: 8.09 s → **20.46 ms** on one chip, 395× faster.
- HEIR is 1.21–3.09× faster than hand-written Native CROSS on one chip.
- Strong scaling from 1 to 8 chips (global batch 8) reaches 7.00–9.27× with vmap
  (maximum: LeNet 16K, 9.265× from full-precision medians), 7.37–7.86× with
  lax.map and 5.12–6.15× for Native CROSS.
- On 8 chips, HEIR (vmap) is 1.20–3.06× faster than Native CROSS (Section 3.3).
- Encrypted predictions match plaintext predictions on all 10,000 test images
  for every configuration.

______________________________________________________________________

## 2. Repository map: which files implement what

### 2.1 Compiler (C++/MLIR, TableGen, lit tests)

| Component                                                                                                                               | Files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **OutlineCompiledRegions** (moves the server computation into one region)                                                               | [`lib/Dialect/JaxiteWord/Transforms/OutlineCompiledRegions.cpp`](../lib/Dialect/JaxiteWord/Transforms/OutlineCompiledRegions.cpp), [`.h`](../lib/Dialect/JaxiteWord/Transforms/OutlineCompiledRegions.h), [`Passes.td`](../lib/Dialect/JaxiteWord/Transforms/Passes.td); test [`tests/Dialect/JaxiteWord/Transforms/outline_compiled_regions.mlir`](../tests/Dialect/JaxiteWord/Transforms/outline_compiled_regions.mlir)                                                                                                                                                                                                                                                  |
| `jaxiteword.compiled_region` op                                                                                                         | [`lib/Dialect/JaxiteWord/IR/JaxiteWordOps.td`](../lib/Dialect/JaxiteWord/IR/JaxiteWordOps.td); test [`tests/Dialect/JaxiteWord/IR/verifier.mlir`](../tests/Dialect/JaxiteWord/IR/verifier.mlir)                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Level-aware encoding                                                                                                                    | [`lib/Dialect/JaxiteWord/Transforms/AnnotateEncodeRescaleLevels.cpp`](../lib/Dialect/JaxiteWord/Transforms/AnnotateEncodeRescaleLevels.cpp), [`lib/Dialect/LWE/Conversions/LWEToJaxiteWord/LWEToJaxiteWord.cpp`](../lib/Dialect/LWE/Conversions/LWEToJaxiteWord/LWEToJaxiteWord.cpp); tests [`annotate_encode_rescale_levels.mlir`](../tests/Dialect/JaxiteWord/Transforms/annotate_encode_rescale_levels.mlir), [`lwe_to_jaxiteword/smoke_test.mlir`](../tests/Dialect/LWE/Conversions/lwe_to_jaxiteword/smoke_test.mlir)                                                                                                                                                 |
| Crypto-context configuration                                                                                                            | [`lib/Dialect/JaxiteWord/Transforms/ConfigureCryptoContext.cpp`](../lib/Dialect/JaxiteWord/Transforms/ConfigureCryptoContext.cpp); tests [`configure_crypto_context.mlir`](../tests/Dialect/JaxiteWord/Transforms/configure_crypto_context.mlir), [`configure_crypto_context_defaults.mlir`](../tests/Dialect/JaxiteWord/Transforms/configure_crypto_context_defaults.mlir)                                                                                                                                                                                                                                                                                                |
| JaxiteWord compilation target (`backend.jaxiteword` module attribute, target registration)                                              | [`lib/Target/JaxiteWord/TargetConfig.td`](../lib/Target/JaxiteWord/TargetConfig.td), [`lib/Target/CompilationTarget/AllTargets.td`](../lib/Target/CompilationTarget/AllTargets.td), [`RegisterAllBackends.cpp`](../lib/Target/CompilationTarget/RegisterAllBackends.cpp), [`lib/Dialect/ModuleAttributes.cpp`](../lib/Dialect/ModuleAttributes.cpp), [`.h`](../lib/Dialect/ModuleAttributes.h), [`lib/Transforms/AnnotateModule/AnnotateModule.cpp`](../lib/Transforms/AnnotateModule/AnnotateModule.cpp), [`.td`](../lib/Transforms/AnnotateModule/AnnotateModule.td); test [`tests/Transforms/annotate_module/pass.mlir`](../tests/Transforms/annotate_module/pass.mlir) |
| **Emitter / raw-array execution** (region → one `jax.jit` function over raw arrays, round-trip float literals, float64 decrypt buffers) | [`lib/Target/JaxiteWord/JaxiteWordEmitter.cpp`](../lib/Target/JaxiteWord/JaxiteWordEmitter.cpp); tests [`tests/Emitter/JaxiteWord/emit_jaxiteword.mlir`](../tests/Emitter/JaxiteWord/emit_jaxiteword.mlir), [`emit_float_constants.mlir`](../tests/Emitter/JaxiteWord/emit_float_constants.mlir), [`emit_decrypt_float64.mlir`](../tests/Emitter/JaxiteWord/emit_decrypt_float64.mlir)                                                                                                                                                                                                                                                                                     |
| **Runtime: prepared execution and multi-chip plan** (Python emitted with each program)                                                  | [`lib/Target/JaxiteWord/JaxiteWordTemplates.h`](../lib/Target/JaxiteWord/JaxiteWordTemplates.h). It contains: the prepared plan (`execute`, `execute_raw`, offline plaintext/key preparation `_prepare_compiled_*`); `_DataParallelPlan` (multi-chip, `jax.shard_map` over a device mesh with `jax.lax.map` per chip); `_compiled_shard_map` (JAX version shim); and `_compiled_device_prefix` (chooses which chips to use for a given batch)                                                                                                                                                                                                                              |

### 2.2 Benchmark, validation and serving harness ([`tests/CROSS/`](../tests/CROSS/))

| Purpose                                                                                                            | Files                                                                                                                                                                                                                                                                                                                                |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Build the benchmark programs (weights → MLIR → `heir-opt` → `heir-translate --emit-jaxiteword`)                    | [`build_model_programs.py`](../tests/CROSS/build_model_programs.py), [`export_model_mlir.py`](../tests/CROSS/export_model_mlir.py), parameter catalog [`benchmark_params.json`](../tests/CROSS/benchmark_params.json)                                                                                                                |
| Model manifest (AlexNet-Tiny, LeNet; ring degrees; tolerances) and input adapters                                  | [`benchmark_models.json`](../tests/CROSS/benchmark_models.json), [`benchmark_model_adapters.py`](../tests/CROSS/benchmark_model_adapters.py)                                                                                                                                                                                         |
| Single-chip HEIR benchmark (public API, prepared, raw)                                                             | [`run_heir_model_benchmark.py`](../tests/CROSS/run_heir_model_benchmark.py), [`benchmark_raw_compiled_model.py`](../tests/CROSS/benchmark_raw_compiled_model.py)                                                                                                                                                                     |
| Single-chip Native CROSS baseline                                                                                  | [`benchmark_native_model.py`](../tests/CROSS/benchmark_native_model.py)                                                                                                                                                                                                                                                              |
| **Multi-chip serving**, HEIR (data-parallel plan) and Native CROSS                                                 | [`benchmark_data_parallel.py`](../tests/CROSS/benchmark_data_parallel.py), [`benchmark_native_multichip.py`](../tests/CROSS/benchmark_native_multichip.py)                                                                                                                                                                           |
| Single-chip XProf tracing (HEIR)                                                                                   | [`trace_single_chip_heir.py`](../tests/CROSS/trace_single_chip_heir.py)                                                                                                                                                                                                                                                              |
| **Correctness validation** (paired plaintext / native / HEIR accuracy over the test set; f64 precision comparison) | [`paired_model_accuracy.py`](../tests/CROSS/paired_model_accuracy.py), [`run_paired_accuracy_queue.py`](../tests/CROSS/run_paired_accuracy_queue.py), [`collect_paired_accuracy_queue.py`](../tests/CROSS/collect_paired_accuracy_queue.py), [`compare_f64_precision_campaign.py`](../tests/CROSS/compare_f64_precision_campaign.py) |
| TPU job scheduling                                                                                                 | [`schedule_raw_compiled_benchmarks.py`](../tests/CROSS/schedule_raw_compiled_benchmarks.py)                                                                                                                                                                                                                                          |
| CPU unit tests for the harness and the multi-chip plan                                                             | [`test_data_parallel_plan.py`](../tests/CROSS/test_data_parallel_plan.py), [`test_compiled_output_metadata.py`](../tests/CROSS/test_compiled_output_metadata.py), [`test_schedule_raw_compiled_benchmarks.py`](../tests/CROSS/test_schedule_raw_compiled_benchmarks.py)                                                              |

### 2.3 Analysis, results and figures ([`cs595/`](./))

```
cs595/
├── README.md                     this file
├── requirements-tpu.txt          pip freeze of the TPU VM environment (JAX 0.6.2, libtpu 0.0.17)
├── analysis/
│   ├── performance_attribution.md   quantitative attribution write-up (Section 3)
│   ├── api_trace.py              public-API trace: count TPU executables, TPU busy time
│   ├── xplane_hlo.py             read XProf .xplane.pb: per-op events + compiled HLO modules
│   ├── extract_hlo_stats.py      XProf hlo_stats → per-op self time / HBM accounting
│   ├── extract_timeline.py, idle_gaps.py, dropped_events.py   step timeline, idle gaps, lost trace events
│   ├── hlo_between.py, kernel_list.py, family_decomp.py, family_table.py   kernel families (MAC, rotation, NTT, ...)
│   ├── wide_mac_table.py, inspect_wide_kernel.py, wide_kernel_lineage.py, mac_trace_summary.py   wide-MAC analysis
│   ├── fusion_scaling.py         fusion counts vs local batch
│   ├── heir_ir/mac_trees.py, heir_ir/sharing.py   MAC tree widths / cross-tree ciphertext sharing in HEIR IR
│   ├── patch_program.py          program variants: --vmap (per-chip vmap), --cap S (fusion-width cap)
│   ├── mac_bench.py, run_micro.sh   isolated 64-term MAC kernel: placement / VMEM micro-benchmark
│   ├── run_matrix.sh, split_kernels2.py, aggregate.py, xcheck.py, report.py, report_body.html   fusion-restriction matrix
│   ├── phases.py                 online/offline phase tables from benchmark JSONs
│   └── multichip/                run scripts + trace analysis for the 1/2/4/8-chip study
├── results/
│   ├── historical/               public-API baseline (8.09 s), Oct 13 prepared HEIR + Native CROSS single chip
│   ├── single_chip/{vmap,laxmap,native}/   1-chip, global-batch-8 runs (scaling baselines)
│   ├── multichip/{heir_vmap,heir_laxmap,native}/   2/4/8-chip runs + scaling_summary_server_ms_per_image.json
│   ├── correctness/              10,000-image paired accuracy; f64 precision campaign
│   ├── attribution/              public-API trace summaries (executables, TPU busy)
│   ├── wide_mac/                 wide-MAC + family breakdown (24 configs), split study, MAC micro-benchmark
│   ├── fusion_matrix/            36-config fusion-restriction matrix (+ bit-identity checks, HTML report)
│   └── granularity/              compiled-region granularity sweep (one region → one jit per HE op)
└── figures/
    ├── make_figures.py           regenerates every figure from results/ (CPU only)
    └── fig1..fig5 (.png, .pdf)
```

______________________________________________________________________

## 3. Results and analysis (report sections)

Labels: **\[M\]** measured; **\[D\]** derived from measurements or XLA's cost
model; **\[H\]** hypothesis. Full write-up with every table:
[`analysis/performance_attribution.md`](analysis/performance_attribution.md).

### 3.1 From 8.09 s to 20.46 ms (single chip, AlexNet-Tiny 8K)

| Stage                                              |      Latency | Source                                                                                                                                 |
| -------------------------------------------------- | -----------: | -------------------------------------------------------------------------------------------------------------------------------------- |
| Public CROSS API path (Sep 2026; warm median)      |   8,092.5 ms | [`results/historical/public_api_rotation_init_ab_v2_comparison.csv`](results/historical/public_api_rotation_init_ab_v2_comparison.csv) |
| HEIR compiled region, prepared execution (Oct 13)  |     20.52 ms | [`results/historical/heir_prepared_20261013_summary.json`](results/historical/heir_prepared_20261013_summary.json)                     |
| HEIR compiled region, raw-array execution (Oct 13) | **20.46 ms** | same file, `raw_median_s`                                                                                                              |

- **\[M\]** The public-API path ran 111,008 TPU executables per AlexNet
  inference (213,701 for LeNet). The TPU was busy only 7.8–10.8% of wall time.
- **\[D\]** About 92% of the gain is host time (7,070 ms → about 1.2 ms) and
  about 8% is device time (600 → 19.6 ms).
- **\[M\]** Granularity sweep (AlexNet-Tiny 16K): one `jit` per HE op runs in
  42.8 ms, against 37.6 ms for one region and 8,790 ms for the public API.
  Removing primitive-level dispatch recovers about 99.4% of the gap.
  Whole-region fusion adds the last 14%
  ([`results/granularity/summary.md`](results/granularity/summary.md)).
- Figure: [`figures/fig1_progression.png`](figures/fig1_progression.png).

### 3.2 Single chip vs Native CROSS

Oct 13 raw medians, one image ([`results/historical/`](results/historical/)):

|                   | AlexNet 8K | AlexNet 16K | AlexNet 32K | LeNet 8K | LeNet 16K | LeNet 32K |
| ----------------- | ---------: | ----------: | ----------: | -------: | --------: | --------: |
| HEIR (ms)         |      20.46 |       37.58 |       83.12 |    42.30 |     91.34 |    214.50 |
| Native CROSS (ms) |      46.27 |       88.71 |      256.55 |    59.27 |    110.71 |    285.96 |
| Native / HEIR     |      2.26× |       2.36× |       3.09× |    1.40× |     1.21× |     1.33× |

Figure:
[`figures/fig2_single_chip_vs_native.png`](figures/fig2_single_chip_vs_native.png).

### 3.3 Strong scaling across 1/2/4/8 chips

Global batch 8, server time per image (Nov 24). Source:
[`results/multichip/scaling_summary_server_ms_per_image.json`](results/multichip/scaling_summary_server_ms_per_image.json),
per-run JSONs in [`results/single_chip/`](results/single_chip/) and
[`results/multichip/`](results/multichip/).

| Strategy                 | Speedup at 8 chips (S(8)) | C(8)/C(1) | Host factor |
| ------------------------ | ------------------------: | --------: | ----------: |
| HEIR, per-chip `vmap`    |                 7.00–9.27 | 0.92–1.21 |   0.93–0.98 |
| HEIR, per-chip `lax.map` |                 7.37–7.86 | 0.99–1.00 |   0.93–0.98 |
| Native CROSS             |                 5.12–6.15 | 0.65–0.78 |   0.98–0.99 |

All speedups are S(n) = (ms per image on 1 chip) / (ms per image on n chips),
computed from the full-precision medians in
`scaling_summary_server_ms_per_image.json`. `figures/make_figures.py` computes
the same values from the same file.

**Maximum speedup, LeNet 16K with vmap:**

- 1 chip: 107.68186 ms per image (batch median 861.455 ms ÷ 8).
- 8 chips: 11.62239 ms per image (batch median 92.979 ms ÷ 8).
- S(8) = 107.68186 / 11.62239 = **9.265×**, reported as **9.27×** to two
  decimals.
- Rounded table values (861.45 / 92.98 ms) give the same 9.27×.
- No committed result file gives 9.25×. If a 9.25× figure appears in an earlier
  draft, it does not match these medians and should be replaced by 9.27×.

**Native CROSS / HEIR (vmap) server time per image**, same file (above 1 means
HEIR is faster; "—" means the run is missing):

| Chips | AlexNet 8K | AlexNet 16K | AlexNet 32K | LeNet 8K | LeNet 16K | LeNet 32K |
| ----: | ---------: | ----------: | ----------: | -------: | --------: | --------: |
|     1 |      1.65× |       1.56× |           — |    0.80× |     0.79× |         — |
|     2 |      1.99× |       1.66× |       2.40× |    0.92× |     0.82× |     1.13× |
|     4 |      2.27× |       2.09× |       2.64× |    1.23× |     0.99× |     1.18× |
|     8 |      2.26× |       2.31× |       3.06× |    1.37× |     1.20× |         — |

At 1 chip with 8 images, Native CROSS is faster than HEIR vmap on LeNet
(0.79–0.80×). This is the batch-8 wide-MAC effect described in Section 3.8. HEIR
pulls ahead as each chip's local batch shrinks.

- **\[M\]** **S(8) = 8 × C(8)/C(1) × host factor**, where C(b) is device time
  per image at b images per chip. This identity is exact.
- Superlinear vmap speedups (>8) occur because vmap's per-image device cost is
  10–21% *higher* at 8 images per chip (the 1-chip case) than at 1 image per
  chip. They do not come from extra parallel capacity.
- Native CROSS scales sublinearly because batching amortizes its work on one
  chip, so C(8)/C(1) is below 1.
- Native 32K has no 1-chip baseline (not run), and the Native LeNet 32K 8-chip
  run exited with an error. Those points are missing (`null` in the JSON). No
  speedup or ratio is computed for them, and the figure labels them instead of
  plotting them.
- Figure: [`figures/fig3_strong_scaling.png`](figures/fig3_strong_scaling.png).

### 3.4 Quantitative attribution

| Factor             | Evidence                                                                                                                                       |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Software overhead  | **\[M\]** 92% of the 8.09 s → 21 ms gain is host time; TPU busy rises from about 8% to 99.5–99.9% of a step                                    |
| Computational work | **\[D\]** At 1 image per chip, Native CROSS does 1.42–3.23× more vector work; HEIR's vector throughput is equal or slightly lower (0.75–0.95×) |
| Fusion             | **\[M\]** HEIR has about 2.2× fewer kernels and spends 3–5× less time in non-arithmetic kernels (copy, transpose, other)                       |
| HBM movement       | **\[M, accounting\]** HEIR moves 1.2–2.7× less XProf HBM traffic per image at 1 image per chip                                                 |
| Local batch        | **\[M\]** At 8 images per chip, LeNet reverses (HEIR 5.53 vs 4.91 GB/image at 8K)                                                              |

Figure:
[`figures/fig4_device_and_hbm_attribution.png`](figures/fig4_device_and_hbm_attribution.png).

### 3.5 Software overhead and fragmentation

- **\[M\]** In the public-API path, 1,045 HE calls (AlexNet) or 3,345 (LeNet)
  each launched 64–106 JAX executions averaging about 5 µs of device time.
- **\[M\]** Removing the ciphertext wrappers without compiling saves only 3%.
- **\[M\]** The granularity sweep splits the region into 1, 4 (per layer), 11–28
  (128 ops), …, 1,045 (one op) jitted segments. All variants are bit-exact to
  the single region. Every variant, even one op per segment, stays within 33–43
  ms (AlexNet-Tiny 16K) or 36–43 ms (LeNet 8K). Fragmenting into jitted segments
  therefore costs far less than dispatching each op through the public API.
  Medium segments (`ops128`) are even 10–13% faster than one region and need
  2–5× less peak host memory to compile.
- **\[M\]** HEIR's host overhead per call for LeNet is 3.3–5.1 ms against
  native's 1.1–1.6 ms. **\[H\]** The likely cause is about 1,972 static operands
  passed as runtime arguments.

### 3.6 Computational work

**\[M\]** Exact HEIR op counts per inference, from the generated code:

| Model        | Plaintext multiplies | Rotations |  Adds | Rescales |
| ------------ | -------------------: | --------: | ----: | -------: |
| AlexNet-Tiny |                  464 |        77 |   466 |       28 |
| LeNet        |                1,584 |       128 | 1,586 |       37 |

- **\[D\]** From XLA's cost model: Native CROSS does 1.42× (LeNet) to 2.28–3.23×
  (AlexNet) more vector work.
- Native CROSS's own op counts were not recorded, so no Native operation table
  is given.

### 3.7 Estimated HBM movement

**\[M, accounting\]** XProf HBM GB per image, HEIR / Native, at 1 image per
chip:

| Config      | HEIR | Native |
| ----------- | ---: | -----: |
| AlexNet 8K  | 1.90 |   4.72 |
| AlexNet 16K | 4.62 |  11.73 |
| AlexNet 32K | 14.3 |   38.0 |
| LeNet 8K    | 4.45 |   6.13 |
| LeNet 16K   | 13.5 |   16.0 |

These are XProf bandwidth × time estimates, not hardware counters.

### 3.8 Local batch, memory behavior and wide MAC

- **\[M\]** In LeNet 8K, wide-MAC time per image rises from 14.4 to 31.7 ms
  between 1 and 8 images per chip. That rise is more than twice the net device
  increase. Over the same range the HBM-resident share of MAC inputs rises from
  11% to 67%.
- The same trend holds in all 6 configurations
  ([`results/wide_mac/wide_mac_24configs.csv`](results/wide_mac/wide_mac_24configs.csv),
  [`family_breakdown_24configs.csv`](results/wide_mac/family_breakdown_24configs.csv)).
- **\[M, controlled\]** Operand placement alone slows the isolated 64-term MAC
  kernel 1.82× (0.884 → 1.611 ms) with the same HLO. Batch size at fixed
  placement has no effect
  ([`results/wide_mac/mac_microbench/`](results/wide_mac/mac_microbench/)).
- **\[M\]** Fusion-restriction matrix (36 configs;
  [`results/fusion_matrix/report.html`](results/fusion_matrix/report.html)):
  capping MAC fusion width lowers MAC inputs' HBM share in all 24 capped
  configs, yet 4 of them get slower. Placement is a strong factor but not a
  sufficient predictor. Capped programs are bit-identical to the originals
  ([`results/fusion_matrix/xcheck/`](results/fusion_matrix/xcheck/)).
- **\[H\]** The full-program causal link from placement to superlinearity is not
  established. Only the isolated kernel has a controlled test.
- Figure:
  [`figures/fig5_local_batch_wide_mac.png`](figures/fig5_local_batch_wide_mac.png).

### 3.9 Correctness

All 10,000 test images were run for every configuration
([`results/correctness/paired_accuracy_10000_20261123.json`](results/correctness/paired_accuracy_10000_20261123.json)).

| Model                     | Plaintext | Native CROSS |   HEIR | Prediction agreement | Max logit difference (HEIR f64 vs plaintext) |
| ------------------------- | --------: | -----------: | -----: | -------------------: | -------------------------------------------: |
| LeNet (8K/16K/32K)        |    98.52% |       98.52% | 98.52% |                 100% |                            1.6e-12 – 6.5e-12 |
| AlexNet-Tiny (8K/16K/32K) |    48.66% |       48.66% | 48.66% |                 100% |                            1.1e-12 – 3.9e-12 |

AlexNet-Tiny's 48.66% is the accuracy of the small trained CIFAR-10 model itself
(plaintext); encryption changes no prediction. The f32-decrypt HEIR path differs
from plaintext by up to 1.3e-4 in logits with identical predictions. The float64
client buffers in this branch remove that difference
([`precision_f64_20261122.json`](results/correctness/precision_f64_20261122.json)).
The multi-chip runs also check that every batched output equals the same
program's single-device output bit for bit (`correctness` field in each
multi-chip JSON).

______________________________________________________________________

## 4. Mapping: results → report tables and figures

| Report item                            | Result file(s)                                                                                                                                            | Figure                                        |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| Latency progression, 8.09 s → 20.46 ms | `results/historical/public_api_rotation_init_ab_v2_comparison.csv`, `results/historical/heir_prepared_20261013_summary.{json,csv}`                        | `figures/fig1_progression.png`                |
| Single chip HEIR vs Native CROSS       | `results/historical/heir_prepared_20261013_summary.csv`, `results/historical/native_cross_20261013_summary.csv`                                           | `figures/fig2_single_chip_vs_native.png`      |
| Strong scaling 1/2/4/8 chips           | `results/multichip/scaling_summary_server_ms_per_image.json`, `results/single_chip/*/`, `results/multichip/*/`                                            | `figures/fig3_strong_scaling.png`             |
| Attribution: device time, HBM          | `analysis/performance_attribution.md` §2–3 (from XProf traces, Section 7)                                                                                 | `figures/fig4_device_and_hbm_attribution.png` |
| Software overhead / executables        | `results/attribution/README.md`, `results/attribution/api_*.json`                                                                                         | —                                             |
| Fragmentation / granularity            | `results/granularity/summary.md`, `summary_all.md`                                                                                                        | —                                             |
| Local batch, wide MAC, HBM placement   | `results/wide_mac/*.csv`, `results/wide_mac/mac_microbench/*.json`, `results/wide_mac/split_study_alexnet16k_lenet8k_gb8.txt`, `mac_placement_tiling.txt` | `figures/fig5_local_batch_wide_mac.png`       |
| Fusion-restriction matrix              | `results/fusion_matrix/matrix.{csv,json}`, `report.html`                                                                                                  | (tables in `report.html`)                     |
| Correctness                            | `results/correctness/*.json`                                                                                                                              | —                                             |

The figure files from the submitted report were not found in the project
workspace. The figures here are regenerated from the same result files by
[`figures/make_figures.py`](figures/make_figures.py). Their numbers match the
report's, but their styling may differ.

How each figure gets its numbers:

- **Figs. 1, 2, 3 and 5** read the committed files in `results/` at run time.
  Fig. 3 computes every speedup from
  `results/multichip/scaling_summary_server_ms_per_image.json`, the same source
  as the tables in Section 3.3.
- **Fig. 4** is the one exception. Its device-time and HBM values are
  transcribed into `make_figures.py` from
  [`analysis/performance_attribution.md`](analysis/performance_attribution.md)
  §2, because the XProf traces they were extracted from are omitted (Section 7).

______________________________________________________________________

## 5. How to reproduce

### 5.1 Prerequisites

- **Compiler:** Bazel (see the HEIR
  [development docs](https://heir.dev/docs/development/)). Build the tools with
  `bazel build //tools:heir-opt //tools:heir-translate`.
- **TPU runtime:** a TPU v6e VM (8 chips for scaling), Python 3.12, and
  `pip install -r cs595/requirements-tpu.txt` (JAX 0.6.2, libtpu 0.0.17).
- **CROSS.** The runs used a development snapshot of CROSS: HEIR runs on commit
  `f6286f4`, Native CROSS runs on `3ca0500`. It is not public (Section 7). The
  public [CROSS](https://github.com/EfficientPPML/CROSS) and
  [jaxite](https://github.com/google/jaxite) repositories provide the same CKKS
  API, but they were not used for these numbers. Set `CROSS_ROOT` to the
  checkout (default `~/CROSS_dev`).
- **Data:** set `CROSS_MNIST_DIR` to the directory with the MNIST IDX test
  images (LeNet). AlexNet-Tiny inputs are read by `benchmark_model_adapters.py`
  from `$CROSS_ROOT/demos`.
- **Scheduling scripts:** set `TPU_PROJECT` and `TPU_ZONE` for the scripts that
  drive remote TPU VMs (`schedule_raw_compiled_benchmarks.py`,
  `collect_paired_accuracy_queue.py`).

### 5.2 Compiler tests (CPU, no TPU)

```bash
bazel test //tests/Dialect/JaxiteWord/... //tests/Emitter/JaxiteWord/... \
  //tests/Transforms/annotate_module/... //tests/Dialect/LWE/Conversions/lwe_to_jaxiteword/...
```

### 5.3 Harness unit tests (CPU, no TPU; 8 simulated devices for the multi-chip plan)

```bash
python3 -m pytest tests/CROSS/test_data_parallel_plan.py \
  tests/CROSS/test_compiled_output_metadata.py tests/CROSS/test_schedule_raw_compiled_benchmarks.py
```

### 5.4 Build the benchmark programs (CPU; needs the trained weights)

```bash
bazel build //tools:heir-opt //tools:heir-translate
python3 tests/CROSS/build_model_programs.py --weights-dir $CROSS_ROOT/demos/maple_data \
  --model lenet --model alexnet-tiny --degree 8192 --degree 16384 --degree 32768
# -> tests/CROSS/{lenet,alexnet}/generated-from-weights/<model>-n<degree>_raw_compiled.py
```

Below, `/path/to/programs/` stands for that output directory. Do not commit the
outputs; they embed the weights. This step:

1. exports the f64 linalg MLIR;
1. runs `heir-opt`: `--annotate-module=backend=jaxiteword`,
   `--torch-linalg-to-ckks`, `--ckks-to-lwe`, `--lwe-to-jaxiteword`,
   `--jaxiteword-annotate-encode-rescale-levels`,
   `--jaxiteword-configure-crypto-context`, `--preprocessing-to-memref`, then
   `--jaxiteword-outline-compiled-regions=maximum-operations=100000 maximum-regions=1`;
1. runs `heir-translate --emit-jaxiteword` to produce `*_raw_compiled.py`.

### 5.5 Correctness (TPU)

```bash
# Paired accuracy over the full test set: plaintext, Native CROSS and HEIR on the same inputs
# --dataset-dir: MNIST IDX directory for LeNet, CIFAR-10 test batch directory for AlexNet-Tiny
for path in plaintext native heir; do
  python3 tests/CROSS/paired_model_accuracy.py --path $path --model lenet-8k --count 10000 \
    --dataset-dir $CROSS_MNIST_DIR --cross-root $CROSS_ROOT \
    --compiled-source /path/to/programs/lenet-n8192_raw_compiled.py \
    --device tpu --output-dir out/paired/lenet-8k
done
python3 tests/CROSS/paired_model_accuracy.py --path aggregate --count 10000 --output-dir out/paired/lenet-8k
```

`paired_model_accuracy.py` checks that the plaintext, native and HEIR records
cover the same inputs, labels, dataset and weight hashes. It reports accuracy,
prediction agreement and logit differences. `run_paired_accuracy_queue.py` and
`collect_paired_accuracy_queue.py` run all six configurations as a TPU job queue
and collect the records. `compare_f64_precision_campaign.py` produced
`precision_f64_20261122.json` from those records (see its docstring).

### 5.6 Single-chip performance (TPU)

```bash
# HEIR prepared / raw compiled region
python3 tests/CROSS/benchmark_raw_compiled_model.py --model alexnet-tiny-8k \
  --compiled-source /path/to/programs/alexnet-tiny-n8192_raw_compiled.py --device tpu \
  --repeats 5 --output out/heir-alexnet-tiny-8k.json [--xprof-dir out/xprof]
# Native CROSS baseline
python3 tests/CROSS/benchmark_native_model.py --model alexnet-tiny-8k --cross-root $CROSS_ROOT \
  --device tpu --output out/native-alexnet-tiny-8k.json
# Public-API baseline (the 8.09 s path); reads the program at the manifest's
# generated_python_path (tests/CROSS/alexnet/generated/alexnet-tiny-n8192_cross.py)
python3 tests/CROSS/run_heir_model_benchmark.py --model alexnet-tiny-8k
```

The public-API program is the per-operation emitter output:
`heir-translate --emit-jaxiteword` on the `*_jaxite_memref.mlir` produced in
5.4, *without* outlining. The September runs used HEIR `55d55f8`, so a program
regenerated at this revision may differ in small details.

### 5.7 Multi-chip scaling (TPU v6e-8)

```bash
# HEIR data-parallel plan: lax.map per chip (the emitted default)
python3 tests/CROSS/benchmark_data_parallel.py --model lenet-8k \
  --compiled-source /path/to/programs/lenet-n8192_raw_compiled.py --support-dir tests/CROSS \
  --cross-root $CROSS_ROOT --device tpu --chip-counts 1,2,4,8 --global-batch 8 \
  --output-dir out/heir-laxmap [--xprof-dir out/xprof]
# vmap per chip: patch the program, then run the same command on the patched copy
python3 cs595/analysis/patch_program.py lenet-n8192_raw_compiled.py lenet-n8192_vmap.py --vmap
# Native CROSS
python3 tests/CROSS/benchmark_native_multichip.py --model lenet-8k --cross-root $CROSS_ROOT \
  --device tpu --chip-counts 1,2,4,8 --global-batch 8 --output-dir out/native
```

The exact queues used for the report are in
[`analysis/multichip/run_heir.sh`](analysis/multichip/run_heir.sh),
[`run_laxmap.sh`](analysis/multichip/run_laxmap.sh) and
[`run_native.sh`](analysis/multichip/run_native.sh). They use the VM directory
layout `$HOME/<campaign>/`.

### 5.8 XProf / HLO analysis (CPU, needs traces)

```bash
python3 cs595/analysis/api_trace.py <public-api-xprof-dir>            # executables, TPU busy
python3 cs595/analysis/extract_hlo_stats.py <trace-dir>               # per-op self time, HBM accounting
python3 cs595/analysis/family_decomp.py <trace-dir> ...               # kernel families per image
python3 cs595/analysis/wide_mac_table.py ...                          # wide-MAC time / placement table
python3 cs595/analysis/split_kernels2.py <trace-dir> <program.py> <hlo_stats.csv.gz> <label> <out.json>
python3 cs595/analysis/heir_ir/mac_trees.py <program.mlir>            # MAC tree widths in HEIR IR
```

Each script's docstring gives its exact arguments. The fusion-restriction matrix
runs as `run_matrix.sh` (TPU), then `split_kernels2.py` and `aggregate.py`
(CPU), then `report.py`. The MAC micro-benchmark runs as `run_micro.sh` (TPU)
with `mac_bench.py`.

### 5.9 Figures (CPU, no TPU)

```bash
python3 cs595/figures/make_figures.py
```

______________________________________________________________________

## 6. Which experiments need TPU hardware

| Experiment                                                  | TPU?              | Notes                                                  |
| ----------------------------------------------------------- | ----------------- | ------------------------------------------------------ |
| Compiler lit tests, harness unit tests                      | No                | CPU; the multi-chip plan test simulates 8 devices      |
| Building programs (`build_model_programs.py`)               | No                | Needs trained weights (Section 7)                      |
| Correctness campaigns (10,000 images × 6 configs × 3 paths) | Yes (v6e)         | Can run on CPU for a few images, but too slow at scale |
| Single-chip latency (HEIR, Native, public API)              | Yes (v6e, 1 chip) |                                                        |
| Strong scaling 1/2/4/8 chips                                | Yes (v6e-8)       |                                                        |
| XProf trace capture                                         | Yes               | Analysis of captured traces runs on CPU                |
| MAC micro-benchmark, fusion matrix, granularity sweep       | Yes (v6e)         | Aggregation/report scripts run on CPU                  |
| HLO / trace analysis scripts, figures                       | No                | Run on committed summaries or captured traces          |

______________________________________________________________________

## 7. Omitted artifacts

| Artifact (filename / pattern)                                                                                            | Purpose                                                                         | Reason omitted                                                                                                                                                               |
| ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CROSS development source (`CROSS_dev` @ `f6286f4`, `3ca0500`)                                                            | CKKS-on-TPU runtime used by every TPU run; Native CROSS baseline implementation | Private repository not owned by the student; not redistributable. The public CROSS/jaxite repos expose the same API                                                          |
| Trained weights `demos/maple_data/*.bin`                                                                                 | AlexNet-Tiny and LeNet weights                                                  | Part of the private CROSS repository                                                                                                                                         |
| Generated programs `*_raw_compiled.py`, `*_cross.py`, `*_jaxite_memref.mlir`, `*_raw_compiled.mlir`, exported model MLIR | Inputs to all benchmarks                                                        | Embed the trained weights as constants (5–27 MB each); can be rebuilt with `build_model_programs.py` given the weights                                                       |
| XProf traces (`*.xplane.pb`, `*-xprof.tar.gz`; about 60 GB)                                                              | Source of per-kernel device time, HBM accounting, executable counts             | Size; they also embed generated program source and weights. Summaries extracted from them are committed (`results/attribution`, `results/wide_mac`, `results/fusion_matrix`) |
| Per-example records `paired-model-campaigns/**/{plaintext,native,heir}.jsonl` (about 490 MB)                             | Per-image logits for the correctness campaign                                   | Size; aggregate statistics per configuration are committed in `results/correctness/`                                                                                         |
| Compiled HLO dumps from the MAC micro-benchmark (`micro-results/hlo/*.hlo.txt`, 12 MB)                                   | Inspect placement / prefetch changes                                            | Size; the summary `results/wide_mac/mac_microbench/hlo_diff.txt` is committed                                                                                                |
| TPU VM logs, queue logs, VM-side helper/watch scripts                                                                    | Job bookkeeping                                                                 | Contain cloud project, zone and VM identifiers; no result data                                                                                                               |
| Segmentation generator for the granularity sweep variants (`full`, `layer`, `opsK`)                                      | Produced the segmented programs in `results/granularity`                        | Could not be located in the project workspace; results and bit-exact checks are committed                                                                                    |
| Original figure files of the submitted report                                                                            | —                                                                               | Not found in the workspace; regenerated by `figures/make_figures.py`                                                                                                         |
| Unrelated branches/work (e.g. `test/networks-tpu` generated network programs, LoLa experiments)                          | Other projects                                                                  | Not part of CS595                                                                                                                                                            |

The committed result JSONs have home-directory paths normalized to `~`, and VM
names replaced by `tpu-vm-A/B/C`.

______________________________________________________________________

## 8. Limitations and caveats

- **Security.** Only the 32K configurations meet 128-bit security. For log2(QP)
  = 665, the HE-standard maxima are 218 bits at 8K and 438 at 16K, so 8K and 16K
  are performance proxies. They run the same circuit at smaller ciphertexts.
- **Mixed revisions.** The public-API runs date from Sep 7 (HEIR `55d55f8`);
  prepared runs from Oct 13; multi-chip runs from Nov 24; the granularity sweep
  and fusion matrix from Dec 3. All use JAX 0.6.2 and libtpu 0.0.17.
- **Single samples.** The public-API traces are one warm call each.
- **Cost model.** Model FLOPs come from XLA's cost model and count integer
  operations.
- **Recorded events only.** XProf HBM is bandwidth × time accounting, and some
  HEIR 8-image traces lose events, which `dropped_events.py` estimates.
- **Multi-chip API.** HEIR's multi-device implementation is `jax.shard_map`: one
  instance of the compiled program per chip over a 1-D mesh, with `jax.lax.map`
  per chip by default and an optional `jax.vmap` variant
  (`patch_program.py --vmap`). "pmap-style" describes this distribution pattern,
  not the API; HEIR does not call `jax.pmap`. Requests are independent, so there
  is no cross-chip communication. The Native CROSS baseline uses CROSS's own
  `jax.pmap`-based `Mapping`.

<!-- mdformat global-off -->
