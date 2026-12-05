#!/usr/bin/env python3
"""Find plaintext multiply-accumulate trees in the JaxiteWord IR that is fed to --emit-jaxiteword.

Backward def-use traversal from every jaxiteword.add whose result is NOT consumed as an internal node
of a larger tree (root). Children: an operand defined by jaxiteword.add with exactly one use is an
internal node (recurse); anything else is a leaf, classified by its defining op
(mul_plain = a MAC term; rot, block argument, other = non-product addend).
Usage: mac_trees.py <x_raw_compiled.mlir> [--show N]  (prints histogram; --show prints tree N)
"""
import collections, re, sys

path = sys.argv[1]
show = (
    int(sys.argv[sys.argv.index("--show") + 1])
    if "--show" in sys.argv
    else None
)
text = open(path).read().splitlines()
start = next(
    i for i, l in enumerate(text) if "jaxiteword.compiled_region " in l
)
end = next(
    i
    for i in range(start, len(text))
    if "jaxiteword.compiled_region_yield" in text[i]
)
OP = re.compile(
    r"\s*(%[\w.]+) = jaxiteword\.(\w+) (.*?)(?: <[^>]*>)? : \((.*)\) -> (\S+)"
)
defs, uses, lineno = {}, collections.Counter(), {}
for i in range(start + 2, end + 1):
  l = text[i]
  for v in re.findall(r"%[\w.]+", l.split(" = ", 1)[-1] if " = " in l else l):
    uses[v] += 1
  m = OP.match(l)
  if not m:
    continue
  res, op, args = m.group(1), m.group(2), re.findall(r"%[\w.]+", m.group(3))
  ct_args = [
      a for a in args if not a.startswith("%arg")
  ]  # drop crypto context / eval key
  defs[res] = (op, ct_args, m.group(5))
  lineno[res] = i + 1


def is_internal(v):
  return v in defs and defs[v][0] == "add" and uses[v] == 1


parent_is_add = set()
for r, (op, args, _) in defs.items():
  if op == "add":
    for a in args:
      if is_internal(a):
        parent_is_add.add(a)
roots = [
    r
    for r, (op, _, _) in defs.items()
    if op == "add" and r not in parent_is_add
]


def walk(v, depth=0, out=None, nodes=None):
  out = out if out is not None else []
  nodes = nodes if nodes is not None else []
  op, args, ty = defs[v]
  nodes.append(v)
  for a in args:
    if is_internal(a):
      walk(a, depth + 1, out, nodes)
    else:
      kind = defs[a][0] if a in defs else "region-arg"
      src = None
      if kind == "mul_plain":
        c = defs[a][1][0]
        src = defs[c][0] if c in defs else "region-arg"
      out.append((a, kind, src))
  return out, nodes


trees = []
for r in roots:
  leaves, nodes = walk(r)
  nmul = sum(1 for _, k, _ in leaves if k == "mul_plain")
  if nmul >= 2:
    trees.append((lineno[r], r, leaves, nodes))
trees.sort()
hist = collections.Counter()
for ln, r, leaves, nodes in trees:
  sig = collections.Counter(
      k if k != "mul_plain" else f"mul_plain(ct from {s})" for _, k, s in leaves
  )
  hist[tuple(sorted(sig.items()))] += 1
print(
    f"{path.split('/')[-1]}: {len(defs)} ops in region,"
    f" {sum(1 for d in defs.values() if d[0]=='add')} adds,"
    f" {sum(1 for d in defs.values() if d[0]=='mul_plain')} mul_plain; MAC"
    f" trees (>=2 product leaves): {len(trees)}"
)
mp_in = sum(sum(1 for _, k, _ in t[2] if k == "mul_plain") for t in trees)
print(f"  mul_plain results covered by trees: {mp_in}")
for sig, n in sorted(hist.items(), key=lambda z: -sum(c for _, c in z[0])):
  print(f"  {n:3d} x  " + ", ".join(f"{c} {k}" for k, c in sig))
if show is not None:
  ln, r, leaves, nodes = trees[show]
  print(
      f"\n--- tree {show}: root {r} at line {ln}, {len(nodes)} add nodes,"
      f" {len(leaves)} leaves"
  )
  keep = set(nodes) | {a for a, _, _ in leaves}
  for a, k, s in leaves:
    if k == "mul_plain":
      keep.add(defs[a][1][0])
  for v in sorted(keep, key=lambda v: lineno.get(v, 0)):
    if v in lineno:
      print(f"  L{lineno[v]}: " + text[lineno[v] - 1].strip()[:200])
