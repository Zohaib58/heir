#!/usr/bin/env python3
"""From the pre-emitter JaxiteWord IR: per MAC tree, its root fan-out (uses), and how many trees
share each ciphertext operand of mul_plain (cross-tree sharing). Also ciphertext level types.
Usage: sharing.py <x_raw_compiled.mlir>"""
import collections, re, sys

text = open(sys.argv[1]).read().splitlines()
start = next(
    i for i, l in enumerate(text) if "jaxiteword.compiled_region " in l
)
end = next(
    i
    for i in range(start, len(text))
    if "jaxiteword.compiled_region_yield" in text[i]
)
OP = re.compile(
    r"\s*(%[\w.]+) = jaxiteword\.(\w+) (.*?)(?: <([^>]*)>)? : \((.*)\) -> (\S+)"
)
defs, uses, users = {}, collections.Counter(), collections.defaultdict(list)
for i in range(start + 2, end + 1):
  l = text[i]
  m = OP.match(l)
  rhs = l.split(" = ", 1)[-1] if " = " in l else l
  vals = re.findall(r"%[\w.]+", rhs)
  for v in vals:
    uses[v] += 1
  if not m:
    continue
  res, op, args, attr, tys, rty = m.groups()
  ct_args = [
      a for a in re.findall(r"%[\w.]+", args) if not a.startswith("%arg")
  ]
  defs[res] = (op, ct_args, attr, tys, rty, i + 1)
  for a in ct_args:
    users[a].append(res)
internal = lambda v: v in defs and defs[v][0] == "add" and uses[v] == 1
child = {
    a for v, d in defs.items() if d[0] == "add" for a in d[1] if internal(a)
}
trees = {}
for v, d in defs.items():
  if d[0] != "add" or v in child:
    continue
  stack, muls = [v], []
  while stack:
    x = stack.pop()
    for a in defs[x][1]:
      if internal(a):
        stack.append(a)
      elif a in defs and defs[a][0] == "mul_plain":
        muls.append(a)
  if len(muls) >= 2:
    trees[v] = muls
tree_of_ct = collections.defaultdict(set)
for root, muls in trees.items():
  for m_ in muls:
    tree_of_ct[defs[m_][1][0]].add(root)
share = collections.Counter(len(s) for s in tree_of_ct.values())
fan = collections.Counter((len(trees[r]), uses[r]) for r in trees)
print(sys.argv[1].split("/")[-1])
print(
    "  trees:",
    len(trees),
    "| (terms, root uses) -> count:",
    dict(sorted(fan.items())),
)
print(
    "  ciphertext operands of mul_plain:",
    len(tree_of_ct),
    "| (trees sharing it) -> count:",
    dict(sorted(share.items())),
)
ex = max(tree_of_ct, key=lambda c: len(tree_of_ct[c]))
d = defs.get(ex)
print(
    f"  most shared operand {ex} ="
    f" {('jaxiteword.' + d[0] + (' <' + d[2] + '>' if d[2] else '') + ' : ' + d[4]) if d else 'region argument'} ->"
    f" used by {len(tree_of_ct[ex])} trees"
)
multi = [r for r in trees if uses[r] > 1]
for r in multi[:2]:
  print(
      f"  multi-use root {r} (L{defs[r][5]}, {len(trees[r])} products)"
      " used by:",
      [f"{u}=jaxiteword.{defs[u][0]}" for u in users[r]][:4],
  )
types = collections.Counter(defs[m_][4] for ms in trees.values() for m_ in ms)
print("  mul_plain result types:", dict(types))
