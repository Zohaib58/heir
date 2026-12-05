#!/usr/bin/env python3
"""Make experiment variants of a HEIR-generated *_raw_compiled.py program.

  --vmap     within a chip, evaluate the local batch with jax.vmap of the
             single-ciphertext program (the variant traced in Experiment 3)
             instead of jax.lax.map.
  --cap S    cap plaintext multiply-accumulate fusion width: inside the compiled
             region, every add whose subtree reaches >= S product terms is
             materialized with jax.lax.optimization_barrier, so no fused add
             tree spans more than about 2S products. Semantics are unchanged.

Usage: patch_program.py IN OUT [--vmap] [--cap S]
"""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--vmap", action="store_true")
ap.add_argument("--cap", type=int, default=0)
a = ap.parse_args()
text = open(a.src).read()

if a.vmap:
  old = "outputs = jax.lax.map(lambda one: raw(one[None], static), payload)"
  if old not in text:
    raise SystemExit("lax.map line not found")
  text = text.replace(
      old, "outputs = jax.vmap(lambda one: raw(one[None], static))(payload)"
  )

if a.cap:
  lines = text.split("\n")
  start = next(
      i
      for i, l in enumerate(lines)
      if l.lstrip().startswith("def _compiled_region_0_raw(")
  )
  indent = len(lines[start]) - len(lines[start].lstrip())
  end = next(
      i
      for i in range(start + 1, len(lines))
      if lines[i].strip() and (len(lines[i]) - len(lines[i].lstrip())) <= indent
  )
  leaves, out, barriers = {}, [], 0
  mul_re = re.compile(r"^(\s*)(\w+) = \w+\._mul_array\((\w+), (\w+)\)\s*$")
  add_re = re.compile(r"^(\s*)(\w+) = \w+\._add_array\((\w+), (\w+)\)\s*$")
  for i, line in enumerate(lines):
    out.append(line)
    if not start < i < end:
      continue
    m = mul_re.match(line)
    if m:
      leaves[m.group(2)] = 1
      continue
    m = add_re.match(line)
    if m:
      sp, v, x, y = m.groups()
      n = leaves.get(x, 1) + leaves.get(y, 1)
      if n >= a.cap:
        out.append(f"{sp}{v} = jax.lax.optimization_barrier({v})")
        barriers += 1
        n = 1
      leaves[v] = n
  text = "\n".join(out)
  print(f"inserted {barriers} barriers (cap {a.cap})")

open(a.dst, "w").write(text)
print("wrote", a.dst)
