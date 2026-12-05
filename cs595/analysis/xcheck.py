#!/usr/bin/env python3
"""Cross-variant bit-identity check: Original vs Cap16 vs Cap8 of one model-ring.

Keys and encryption randomness come from secrets/os.urandom, so payloads from separate
benchmark processes cannot be compared. This script builds ONE crypto context, ONE key set
and ONE set of ciphertexts, then compiles the single-device prepared plan of every variant
and compares output payloads bit for bit against the Original's. It also decodes the
Original's outputs against the model's expected logits.

Together with benchmark_data_parallel.py's per-run check (batched vmap output == the same
program's single-device output, bit for bit), this gives
  vmap(cap) == single(cap) == single(original) == vmap(original).

Variant programs must be textually identical to the Original outside _compiled_region_0_raw
(checked here), so the Original's preprocessed plaintexts are reused for every variant.

Usage: xcheck.py --model M --support-dir D --cross-root C --out OUT.json \
         --variant original=PATH --variant cap16=PATH --variant cap8=PATH [--n 2]
"""
import argparse, gc, hashlib, json, re, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--support-dir", type=Path, required=True)
ap.add_argument("--cross-root", type=Path, required=True)
ap.add_argument("--variant", action="append", required=True)
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
variants = [v.split("=", 1) for v in a.variant]
if variants[0][0] != "original":
  raise SystemExit("first --variant must be original=PATH")


def outside_region(path):
  lines = Path(path).read_text().split("\n")
  start = next(
      i
      for i, l in enumerate(lines)
      if l.lstrip().startswith("def _compiled_region_0_raw(")
  )
  ind = len(lines[start]) - len(lines[start].lstrip())
  end = next(
      i
      for i in range(start + 1, len(lines))
      if lines[i].strip() and (len(lines[i]) - len(lines[i].lstrip())) <= ind
  )
  return "\n".join(lines[:start] + lines[end:])


base_text = outside_region(variants[0][1])
same_outside = {k: outside_region(p) == base_text for k, p in variants}
if not all(same_outside.values()):
  raise SystemExit(
      f"variants differ outside the compiled region: {same_outside}"
  )

# CROSS keeps an LRU of 4 per-level parameter sets; _prepare_plaintext_payload checks the dict
# without rebuilding, so a second plan in one process fails after eviction. Level params are
# deterministic re-slices, so disabling eviction changes no values (check-only process).
import os  # noqa: E402

os.environ["CROSS_LEVEL_PARAMS_MAX"] = "64"
sys.path.insert(0, str(a.support_dir.resolve()))
import run_heir_model_benchmark as benchmark  # noqa: E402
from benchmark_model_adapters import get_adapter  # noqa: E402
import numpy as np  # noqa: E402

config = benchmark.load_model_config(a.model, benchmark.DEFAULT_MANIFEST)
entry = config["entry_point"]
runtime = benchmark.import_runtime(a.cross_root)
jax = runtime["jax"]
runtime["np"] = np
base = benchmark.load_generated(Path(variants[0][1]).resolve(), entry)
benchmark.patch_generated_module(base, runtime)
input_value, expected = get_adapter(config["adapter"])(
    config["seed"], str(a.cross_root)
)
ctx, keys, _ = benchmark.prepare_execution(base, config, runtime)
encrypted = [
    (
        getattr(base, f"{entry}__encrypt__arg0")(
            ctx, {}, input_value, keys["public_key"]
        ),
    )
    for _ in range(a.n)
]
benchmark.sync_value(encrypted)
pre = getattr(base, f"{entry}__preprocessing")(ctx, {})
pre = tuple(pre) if isinstance(pre, (tuple, list)) else (pre,)
tol = config["correctness"]

report = {
    "model": a.model,
    "n_ciphertexts": a.n,
    "jax": jax.__version__,
    "device": str(jax.devices()[0]),
    "same_outside_region": same_outside,
    "variants": {},
}
ref = None
for label, path in variants:
  mod = (
      base
      if label == "original"
      else benchmark.load_generated(Path(path).resolve(), entry)
  )
  if mod is not base:
    benchmark.patch_generated_module(mod, runtime)
  t0 = time.perf_counter()
  plan = getattr(mod, f"{entry}__preprocessed__prepare_compiled")(
      ctx, pre, encrypted[0]
  )
  prep_s = time.perf_counter() - t0
  raw = [plan.execute_raw(c) for c in encrypted]
  outs = [np.asarray(jax.device_get(r[0])) for r in raw]
  entry_rep = {
      "program": str(Path(path).resolve()),
      "prepare_s": prep_s,
      "sha256": [hashlib.sha256(o.tobytes()).hexdigest() for o in outs],
      "shape": list(outs[0].shape),
      "dtype": str(outs[0].dtype),
  }
  if label == "original":
    ref = outs
    checks = []
    for c in encrypted:
      out = benchmark.unwrap(plan.execute(c))
      dec = benchmark.decode(
          mod, entry, runtime, ctx, keys, out, float(out._ckks_scale)
      )
      chk = benchmark.correctness(
          dec,
          expected,
          float(tol["abs_tol"]),
          float(tol["rel_tol"]),
          bool(tol.get("require_argmax_match", False)),
      )
      checks.append(
          {"passed": bool(chk["passed"]), "max_error": float(chk["max_error"])}
      )
    entry_rep["logits_vs_expected"] = checks
  else:
    entry_rep["bitwise_equal_to_original"] = [
        bool(np.array_equal(r, o)) for r, o in zip(ref, outs)
    ]
    entry_rep["n_differing_words"] = [
        int((r != o).sum()) for r, o in zip(ref, outs)
    ]
  report["variants"][label] = entry_rep
  print(
      label, {k: v for k, v in entry_rep.items() if k != "sha256"}, flush=True
  )
  del plan, raw, outs
  gc.collect()

v = report["variants"]
report["status"] = (
    "PASS"
    if (
        all(c["passed"] for c in v["original"]["logits_vs_expected"])
        and all(
            all(x["bitwise_equal_to_original"])
            for k, x in v.items()
            if k != "original"
        )
    )
    else "FAIL"
)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(report, indent=2) + "\n")
print("status", report["status"], a.out, flush=True)
