# Performance attribution: where the speedups come from

This is the report's quantitative attribution (sections "8.09 s to 20.46 ms",
"single chip vs Native CROSS", "strong scaling", "software overhead",
"computational work", "HBM movement", "local batch / wide MAC"). Written
2026-12-04 from existing measurements; no new TPU runs were made for it.

The existing artifacts give quantitative evidence for all three categories, but
only one of the comparisons can be split additively. For the original
compiled-region gain, software overhead dominates. HEIR's lead over Native CROSS
at 1 image per chip mostly tracks HEIR doing less arithmetic. The superlinear
speedup comes from per-image device cost at 8 images per chip, not from extra
parallel capacity.

Labels: **\[M\]** measured, **\[D\]** derived from measurements or the XLA cost
model, **\[H\]** hypothesis.

## 1. Software overhead reduction

The original public-API runs on Sep 7 already had full XProf traces of one warm
inference. They were re-processed on 2026-12-04 with
[`api_trace.py`](api_trace.py) to count TPU executables and TPU-busy time
([`results/attribution/`](../results/attribution/)).

| Config           | Warm wall time | TPU executables | TPU busy | Busy share of wall |
| ---------------- | -------------: | --------------: | -------: | -----------------: |
| AlexNet-Tiny 8K  |       7,670 ms |         111,008 |   600 ms |               7.8% |
| AlexNet-Tiny 16K |       9,159 ms |         111,008 |   869 ms |               9.5% |
| LeNet 8K         |      14,765 ms |         213,701 | 1,233 ms |               8.4% |
| LeNet 16K        |      16,800 ms |         213,701 | 1,818 ms |              10.8% |

- **\[M\] The original path was host-bound.** 1,045 HE calls (AlexNet) or 3,345
  (LeNet) became 64–106 small JAX executions each, averaging about 5 µs of
  device time. The TPU sat idle about 90% of the time.
- **\[M\] After the change**, each inference is one executable. Host overhead
  per call is 1.2–5.1 ms against 20–212 ms of device time, and the TPU is busy
  99.5–99.9% of each step (Nov 24 multi-chip traces). On Oct 13 the prepared and
  raw times for AlexNet 8K differ by only 0.06 ms (20.52 vs 20.46 ms).
- **\[D\] Wall-time split of the original gain (AlexNet 8K, 7,670 → about 21
  ms):** about 92% was host time (7,070 ms → about 1.2 ms) and about 8% was
  device time (600 → 19.6 ms). This split is valid because the original path ran
  serially. Even the device side dropped 20–31× across the four configs. That
  drop is itself partly a dispatch effect: thousands of tiny unfused kernels,
  each with fixed cost.
- **\[M\] Three intermediate points help isolate the steps:**
  - **Wrappers alone:** removing the ciphertext wrappers without compiling took
    the first-layer benchmark only from 2,990 to 2,902 ms (−3%). In that run the
    host returned after the full 2.9 s with the device already finished. With
    the compiled region, the host returned in 0.3 ms and then waited 9.3 ms for
    the device.
  - **One jit per HE op** (granularity "ops1" run, AlexNet 16K, Dec 3): 42.8 ms,
    against 37.6 ms for one region and 8,790 ms for the public API. Collapsing
    primitive-level dispatch recovers about 99.4% of the gap. Whole-region
    fusion adds the last 14%.
  - **Oct 12 prepared path:** it took 1,474 ms, yet dispatch started about 1,437
    ms into each step. Pre-dispatch host time was 97% of it, and this was fixed
    by Oct 13.
- **\[M\] Where HEIR is worse:** HEIR's host overhead per call for LeNet is
  3.3–5.1 ms against native's 1.1–1.6 ms. **\[H\]** The likely cause is that
  HEIR passes static operands as runtime arguments (about 1,972 for LeNet).

## 2. Computational efficiency: HEIR vs Native CROSS

Source: Nov 24 traces, 8 chips with 1 image per chip, per-chip device time.

| Config      | Device ms/image (HEIR / native) | Recorded kernels | Vector work, native ÷ HEIR \[D\] | HEIR vector throughput ÷ native \[D\] | XProf HBM GB/image |
| ----------- | ------------------------------: | ---------------: | -------------------------------: | ------------------------------------: | -----------------: |
| AlexNet 8K  |                     19.5 / 45.6 |    16.1k / 35.9k |                            2.28× |                                  0.95 |        1.90 / 4.72 |
| AlexNet 16K |                     37.0 / 88.0 |    20.3k / 41.6k |                            2.28× |                                  0.93 |       4.62 / 11.73 |
| AlexNet 32K |                    82.3 / 255.7 |    22.7k / 55.9k |                            3.23× |                                  0.80 |        14.3 / 38.0 |
| LeNet 8K    |                     40.2 / 58.6 |    27.0k / 51.1k |                            1.42× |                                  0.91 |        4.45 / 6.13 |
| LeNet 16K   |                    88.7 / 110.0 |    32.9k / 53.0k |                            1.42× |                                  0.75 |        13.5 / 16.0 |

- **\[D\] At 1 image per chip, HEIR's lead tracks doing less arithmetic, not
  running kernels faster.** Its vector throughput is equal to or slightly below
  native's.
- **\[M\] Fusion shows up separately:**
  - about 2.2× fewer kernels;
  - wide MAC fusions in HEIR (56 for LeNet 8K) against none in native;
  - 3–5× less time in non-arithmetic kernels (copy/transpose, custom fusion,
    other). For AlexNet 8K that is 4.4 vs 15.2 ms, about 41% of the 26 ms gap.
- **Logical operation counts:**
  - HEIR's are exact, from the generated code: AlexNet has 464 plaintext
    multiplies, 77 rotations, 466 adds and 28 rescales; LeNet has 1,584, 128,
    1,586 and 37.
  - Native's result files only record "4 matvec, 3 square". I found no artifact
    behind the "277 rotations / 2,743 plaintext multiplies" figure, so don't
    cite it without re-deriving it.
- **Not separable:** the two programs differ in both schedule and fusion, so
  this data can't split HEIR's advantage into "less work" and "better fusion".

## 3. Data movement

- **\[M, accounting\] At 1 image per chip,** HEIR shows 1.2–2.7× less XProf HBM
  traffic than native.
- **\[M, accounting\] At 8 images on 1 chip,** LeNet reverses: HEIR is 5.53 vs
  4.91 GB at 8K and 18.8 vs 14.3 GB at 16K. HEIR's vector throughput falls to
  0.49–0.71× native's, and HEIR is slower on LeNet (0.85×).
- **Caveat:** XProf HBM is bandwidth × time accounting, not a hardware counter.
  HEIR's 8-image times are recorded events only, so its true throughput there is
  lower still.
- **\[M, controlled\] Placement alone** slows the isolated 64-term MAC kernel
  1.82× (0.884 → 1.611 ms), with the same HLO and only operand placement
  changed. Changing the batch at fixed placement does nothing (1.360 vs 1.359
  ms).
- **\[M\] Fusion-restriction matrix:** capping MAC fusion width lowered the
  HBM-assigned share of MAC inputs in all 24 capped configs, but 4 got slower.
  HBM placement is a strong factor, not a sufficient predictor.
- **Not measured:** intermediate materialization. No artifact measures it
  directly; only the per-category proxies above exist.

## 4. Superlinear speedup

There is an exact identity:

**S(8) = 8 × \[C(8)/C(1)\] × host factor**

where C(b) is device time per image at b images per chip. Both factors are
measured.

| Strategy                            | C(8)/C(1) | Host factor |      S(8) |
| ----------------------------------- | --------: | ----------: | --------: |
| HEIR, vmap within each chip         | 0.92–1.21 |   0.93–0.98 | 7.00–9.27 |
| HEIR, sequential per chip (no vmap) | 0.99–1.00 |   0.93–0.98 | 7.37–7.86 |
| Native                              | 0.65–0.78 |   0.98–0.99 | 5.12–6.15 |

S(8) values are computed from the full-precision medians in
[`../results/multichip/scaling_summary_server_ms_per_image.json`](../results/multichip/scaling_summary_server_ms_per_image.json).
The maximum, LeNet 16K vmap, is 107.68186 / 11.62239 ms per image = 9.265×,
reported as 9.27×. Native CROSS 32K configurations are missing (no 1-chip run;
LeNet 32K 8-chip run failed), so no S(8) is given for them.

- **\[M\] The superlinearity is fully explained** by HEIR vmap's per-image
  device cost being 10–21% higher at 8 images per chip. Parallel distribution
  itself contributes exactly ×8, minus 2–7% of host dispatch.
- **\[M\] It is a baseline inefficiency:**
  - cost-model work per image is flat (LeNet 8K: 851 vs 842 GFLOP);
  - wide-MAC time per image rises 14.4 → 31.7 ms, more than twice the net device
    increase of 7.9 ms;
  - the MAC kernels' HBM input share rises from 11% to 67%.
- **\[H\] Causal link to placement:** the full-program link isn't established.
  Only the isolated kernel has a controlled placement test.

## Limitations

- **Mixed revisions and harnesses:**
  - public API: Sep 7, HEIR 55d55f8;
  - prepared: Oct 13;
  - multi-chip: Nov 24;
  - granularity sweep: Dec 3. JAX 0.6.2 and libtpu 0.0.17 are common to all.
    Native ran on CROSS 3ca0500 and HEIR on f6286f4.
- **Single samples:** the public-API traces are one warm call each.
- **ops1** exists only for AlexNet 16K and wasn't traced.
- **Model FLOPs** come from XLA's cost model and count integer operations.
- **Security:** the 8K and 16K configurations are not 128-bit secure.

## Experiments for stronger causal claims

1. **One-revision progressive ablation** for all 6 configs, traced with host
   Python annotations: public API → raw arrays without jit → one jit per HE op →
   single region → prepared. All these modes already exist.
1. **Trace the per-HE-op run** to split its +14% into dispatch and lost cross-op
   fusion.
1. **Fixed-schedule comparison:** run HEIR's circuit through native's scan-based
   matrix-vector path (or native's plan unrolled). This separates schedule from
   fusion. Also add an operation counter to native CROSS.
1. **Full-program placement intervention** at 8 images per chip (VMEM override
   or forced placement) to test the superlinearity cause directly.
1. **Static-operand binding** in HEIR, to measure the LeNet host-overhead gap
   against native.

Data sources in this branch: public-API trace summaries in
[`../results/attribution/`](../results/attribution/); prepared/native
single-chip times in [`../results/historical/`](../results/historical/);
multi-chip and per-family numbers in
[`../results/multichip/`](../results/multichip/) and
[`../results/wide_mac/`](../results/wide_mac/); the granularity sweep (ops1) in
[`../results/granularity/`](../results/granularity/); the isolated MAC placement
test in
[`../results/wide_mac/mac_microbench/`](../results/wide_mac/mac_microbench/);
the fusion-restriction matrix in
[`../results/fusion_matrix/`](../results/fusion_matrix/). Per-kernel device
times and XProf HBM numbers were extracted from XProf traces that are not in the
repository (see the README's omitted-artifacts table).

<!-- mdformat global-off -->
