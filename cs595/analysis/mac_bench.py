#!/usr/bin/env python3
"""Isolated wide-MAC kernel benchmark on one TPU chip.

Builds the real CROSS context of a HEIR program, then times a K-term
multiply-accumulate (sum_k ct_k * pt_k) written with the program's own
evaluators (ctx.ptct_mul[level]._mul_array, ctx.he_add[level]._add_array),
vmapped over a batch of B ciphertexts, exactly as HEIR's vmap plan does.

Variants (all with real ciphertexts and real prepared plaintexts):
  fused    one K-term add tree; XLA fuses it into one wide kernel
  split<S> K terms as K/S sub-trees of S terms, each partial sum behind an
           optimization barrier, so no fused kernel has more than S terms

For each (variant, B) it records: median time, time per image, and from the
compiled HLO the widest MAC fusion's operand placement (VMEM vs HBM bytes),
window_config (iterations, estimated cycles, scoped VMEM).

XLA/libtpu flags (e.g. --xla_tpu_override_vmem_size_kib) are process-wide, so
they are passed via LIBTPU_INIT_ARGS by the driver, one process per setting.

Usage: mac_bench.py --program P --model lenet-8k --support-dir D --cross-root C
                    --batches 1,2,4,8 --terms 64 --variants fused,split16
                    --out result.json [--label text]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--program", type=Path, required=True)
  p.add_argument("--model", required=True)
  p.add_argument("--support-dir", type=Path, required=True)
  p.add_argument("--cross-root", type=Path, required=True)
  p.add_argument("--batches", default="1,2,4,8")
  p.add_argument("--terms", default="64", help="comma list")
  p.add_argument("--variants", default="fused,split16")
  p.add_argument("--repeats", type=int, default=15)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--label", default="")
  p.add_argument("--dump-hlo-dir", type=Path)
  return p.parse_args()


SZ = {
    "u8": 1,
    "s8": 1,
    "pred": 1,
    "u16": 2,
    "u32": 4,
    "s32": 4,
    "u64": 8,
    "s64": 8,
    "f32": 4,
}


def shape_bytes(dt, dims):
  return SZ.get(dt, 4) * (math.prod(dims) if dims else 1)


def _balanced_json(raw):
  depth = 0
  for i, ch in enumerate(raw):
    depth += ch == "{"
    depth -= ch == "}"
    if depth == 0:
      return raw[: i + 1]
  return raw


def analyze_hlo(text):
  """Fusions of the ENTRY computation with operand bytes resolved by memory space."""
  lines = text.splitlines()
  start = next(i for i, l in enumerate(lines) if l.startswith("ENTRY"))
  defs, fus = {}, []
  for line in lines[start + 1 :]:
    line = line.strip()
    m = re.match(r"(?:ROOT )?%([\w.-]+) = (.+?) ([a-z][\w-]*)\((.*)$", line)
    if not m:
      continue
    name, shape_txt, op, rest = m.groups()
    defs[name] = shape_txt
    if op != "fusion":
      continue
    args = rest.split(")", 1)[0]
    names = re.findall(r"%([\w.-]+)", args)
    hbm = vmem = 0
    for n in names:
      st = defs.get(n, "")
      for dt, dims, lay in re.findall(r"(\w+)\[([\d,]*)\]\{([^}]*)\}", st):
        b = shape_bytes(dt, [int(x) for x in dims.split(",") if x])
        if "S(1)" in lay:
          vmem += b
        elif "S(2)" not in lay:
          hbm += b
    cfg = {}
    bc = re.search(r"backend_config=(\{.*)", line)
    if bc:
      try:
        j = json.loads(_balanced_json(bc.group(1)))
      except Exception:  # pylint: disable=broad-except
        j = {}
      w = j.get("window_config", {})
      cfg = {
          "iterations": math.prod(
              int(x) for x in w.get("iteration_bounds", ["1"])
          ),
          "out_window": [int(x) for x in w.get("output_window_bounds", [])],
          "est_cycles": int(w.get("estimated_cycles", 0) or 0),
          "scoped_vmem": sum(
              int(x.get("size", 0))
              for x in j.get("used_scoped_memory_configs", [])
          ),
      }
    src = re.search(r'source_file="([^"]+)" source_line=(\d+)', line)
    fus.append({
        "name": name,
        "n_operands": len(names),
        "in_bytes_hbm": hbm,
        "in_bytes_vmem": vmem,
        "out_vmem": "S(1)" in shape_txt,
        "src": (
            (src.group(1).split("/")[-1] + ":" + src.group(2)) if src else ""
        ),
        **cfg,
    })
  fus.sort(key=lambda f: -f["n_operands"])
  return fus


def main():
  a = parse_args()
  os.environ.setdefault("JAX_PLATFORMS", "tpu")
  sys.path.insert(0, str(a.support_dir.resolve()))
  import run_heir_model_benchmark as bench  # pylint: disable=g-import-not-at-top
  from benchmark_model_adapters import get_adapter  # pylint: disable=g-import-not-at-top

  config = bench.load_model_config(a.model, bench.DEFAULT_MANIFEST)
  runtime = bench.import_runtime(a.cross_root)
  jax, jnp = runtime["jax"], runtime["jnp"]
  import numpy as np  # pylint: disable=g-import-not-at-top

  entry = config["entry_point"]
  module = bench.load_generated(a.program.resolve(), entry)
  bench.patch_generated_module(module, runtime)
  t0 = time.perf_counter()
  ctx, keys, _ = bench.prepare_execution(module, config, runtime)
  input_value, _ = get_adapter(config["adapter"])(
      config["seed"], str(a.cross_root)
  )
  ct = getattr(module, f"{entry}__encrypt__arg0")(
      ctx, {}, input_value, keys["public_key"]
  )
  while isinstance(ct, (list, tuple)):
    ct = ct[0]
  level = ctx.max_level
  mul, add = ctx.ptct_mul[level], ctx.he_add[level]
  # real plaintexts from the program's preprocessing, prepared at this level
  term_list = [int(x) for x in a.terms.split(",")]
  max_terms = max(term_list)
  pre = getattr(module, f"{entry}__preprocessing")(ctx, {})
  pre = list(pre) if isinstance(pre, (tuple, list)) else [pre]
  flat = []

  def walk(x, depth=0):
    if depth > 4:
      return
    if isinstance(x, (list, tuple)):
      for y in x:
        walk(y, depth + 1)
    elif isinstance(x, dict):
      for y in x.values():
        walk(y, depth + 1)
    else:
      flat.append(x)

  walk(pre)
  print(
      "preprocessing items:",
      len(flat),
      sorted({type(x).__name__ for x in flat}),
      flush=True,
  )
  pts, errs = [], []
  for item in flat:
    try:
      pts.append(module._prepare_compiled_plaintext(ctx, item, level))
    except Exception as e:  # pylint: disable=broad-except
      errs.append(repr(e)[:200])
      continue
    if len(pts) >= max_terms:
      break
  if len(pts) < max_terms:
    # fall back: prepare plaintext payloads from ciphertext component data (valid residues)
    print(
        f"real plaintexts at level {level}: {len(pts)}; first error:"
        f" {errs[:1]}",
        flush=True,
    )
    base = jnp.asarray(ct.polynomial)[:, :1]
    k = 0
    while len(pts) < max_terms:
      pts.append(
          ctx._param_cache._prepare_plaintext_payload(
              jnp.roll(base, 3 * k + 1, axis=-2), level
          )
      )
      k += 1
  ct_data = jnp.asarray(ct.polynomial)
  print(
      f"setup {time.perf_counter() - t0:.1f}s ct"
      f" {ct_data.shape} {ct_data.dtype} pt {pts[0].shape} {pts[0].dtype} terms"
      f" {term_list}",
      flush=True,
  )

  def tree(vals):
    while len(vals) > 1:
      nxt = [
          add._add_array(vals[i], vals[i + 1])
          for i in range(0, len(vals) - 1, 2)
      ]
      if len(vals) % 2:
        nxt.append(vals[-1])
      vals = nxt
    return vals[0]

  def mac_one(cts, pts_, split):
    prods = [mul._mul_array(c, p) for c, p in zip(cts, pts_)]
    if not split:
      return tree(prods)
    parts = []
    for i in range(0, len(prods), split):
      parts.append(jax.lax.optimization_barrier(tree(prods[i : i + split])))
    return tree(parts)

  dev = jax.devices()[0]
  results = []
  for K, B in [
      (k, b) for k in term_list for b in [int(x) for x in a.batches.split(",")]
  ]:
    # distinct ciphertext buffers per term (different rotations of the data so XLA cannot CSE)
    cts = [
        jax.device_put(
            jnp.stack(
                [jnp.roll(ct_data, k + 7 * b, axis=-2) for b in range(B)]
            ),
            dev,
        )
        for k in range(K)
    ]
    pts_dev = [jax.device_put(p, dev) for p in pts[:K]]
    for variant in a.variants.split(","):
      split = int(variant[5:]) if variant.startswith("split") else 0
      if split and split >= K:
        continue
      fn = jax.jit(
          jax.vmap(lambda cs, ps: mac_one(cs, ps, split), in_axes=(0, None))
      )
      t = time.perf_counter()
      compiled = fn.lower(cts, pts_dev).compile()
      compile_s = time.perf_counter() - t
      text = compiled.as_text()
      if a.dump_hlo_dir:
        a.dump_hlo_dir.mkdir(parents=True, exist_ok=True)
        (
            a.dump_hlo_dir / f"{a.label or 'run'}-k{K}-{variant}-b{B}.hlo.txt"
        ).write_text(text)
      fus = analyze_hlo(text)
      wide = [f for f in fus if f["n_operands"] >= min(K, split or K)]
      out = compiled(cts, pts_dev)
      jax.block_until_ready(out)
      samples = []
      for _ in range(a.repeats):
        t = time.perf_counter()
        jax.block_until_ready(compiled(cts, pts_dev))
        samples.append(time.perf_counter() - t)
      med = statistics.median(samples)
      hb = sum(f["in_bytes_hbm"] for f in wide)
      vb = sum(f["in_bytes_vmem"] for f in wide)
      r = {
          "label": a.label,
          "model": a.model,
          "B": B,
          "terms": K,
          "variant": variant,
          "median_ms": 1e3 * med,
          "ms_per_image": 1e3 * med / B,
          "min_ms": 1e3 * min(samples),
          "compile_s": compile_s,
          "n_fusions": len(fus),
          "n_wide_fusions": len(wide),
          "wide_in_hbm_share": hb / max(1, hb + vb),
          "wide_est_cycles": sum(f.get("est_cycles", 0) for f in wide),
          "wide_iterations": sum(f.get("iterations", 0) for f in wide),
          "wide_scoped_vmem": max(
              [f.get("scoped_vmem", 0) for f in wide] or [0]
          ),
          "wide_out_windows": [f.get("out_window") for f in wide][:4],
          "wide_n_operands": [f["n_operands"] for f in wide][:8],
          "top_fusion_operands": [f["n_operands"] for f in fus][:8],
          "wide_src": sorted({f["src"] for f in wide}),
          "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""),
      }
      r["wide_in_hbm_MiB"] = hb / 2**20
      r["wide_in_vmem_MiB"] = vb / 2**20
      r["ns_per_est_cycle"] = (
          (1e9 * med / r["wide_est_cycles"]) if r["wide_est_cycles"] else None
      )
      results.append(r)
      print(json.dumps(r), flush=True)
      del compiled, fn
    del cts
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
  main()
