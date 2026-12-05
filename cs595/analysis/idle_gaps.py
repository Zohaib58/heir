#!/usr/bin/env python3
"""Where does a TPU sit idle inside a step? Largest gaps between consecutive top-level ops.

Usage: idle_gaps.py <trace-dir> [device]  — prints gap histogram and the ops around the largest gaps.
"""
import collections, re, sys
from pathlib import Path
from jax._src.profiler import ProfileData

pd = ProfileData.from_file(str(next(Path(sys.argv[1]).rglob("*.xplane.pb"))))
want = sys.argv[2] if len(sys.argv) > 2 else "/device:TPU:0"
dev = next(p for p in pd.planes if p.name == want)
lines = {l.name: list(l.events) for l in dev.lines}
mods = sorted(lines["XLA Modules"], key=lambda e: e.start_ns)
ops = sorted(lines["XLA Ops"], key=lambda e: e.start_ns)
asyn = sorted(lines.get("Async XLA Ops", []), key=lambda e: e.start_ns)
short = lambda n: re.sub(r"\.\d+$", "", n.split(" = ")[0].lstrip("%"))
m = mods[1]  # a steady-state step
inside = [o for o in ops if o.start_ns >= m.start_ns and o.end_ns <= m.end_ns]
# top-level ops: drop ones nested inside an earlier op
top, end = [], 0
for o in inside:
  if o.start_ns >= end:
    top.append(o)
    end = o.end_ns
  else:
    end = max(end, o.end_ns)
gaps = []
for a, b in zip(top, top[1:]):
  g = b.start_ns - a.end_ns
  if g > 0:
    gaps.append((g, short(a.name), short(b.name)))
tot = sum(g for g, *_ in gaps)
print(
    f"step {m.duration_ns/1e6:.2f} ms; top-level ops {len(top)}; idle"
    f" {tot/1e6:.2f} ms in {len(gaps)} gaps"
)
hist = collections.Counter()
for g, a, b in gaps:
  hist[
      "<1us"
      if g < 1e3
      else "1-10us"
      if g < 1e4
      else "10-100us"
      if g < 1e5
      else ">=100us"
  ] += g
print("idle by gap size (ms):", {k: round(v / 1e6, 2) for k, v in hist.items()})
after = collections.Counter()
before = collections.Counter()
for g, a, b in gaps:
  after[b] += g
  before[a] += g
print(
    "idle attributed to the op that runs AFTER the gap (top 8, ms):",
    [(k, round(v / 1e6, 2)) for k, v in after.most_common(8)],
)
print(
    "idle attributed to the op BEFORE the gap (top 6, ms):",
    [(k, round(v / 1e6, 2)) for k, v in before.most_common(6)],
)
big = sorted(gaps, reverse=True)[:5]
print(
    "largest gaps (us, before -> after):",
    [(round(g / 1e3, 1), a, b) for g, a, b in big],
)
inside_async = [
    a for a in asyn if a.start_ns >= m.start_ns and a.end_ns <= m.end_ns
]
kinds = collections.Counter(short(a.name) for a in inside_async)
print("async ops in step:", len(inside_async), kinds.most_common(6))
