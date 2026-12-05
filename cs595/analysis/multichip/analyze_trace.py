"""Summarize TPU op time in one XProf Chrome trace (per step, one device)."""

import collections, gzip, json, re, sys
from pathlib import Path

root, steps = Path(sys.argv[1]), int(sys.argv[2])
path = next(root.rglob("*.trace.json.gz"))
events = json.load(gzip.open(path, "rt"))["traceEvents"]
procs, threads = {}, {}
for e in events:
  if e.get("ph") == "M" and e.get("name") == "process_name":
    procs[e["pid"]] = e["args"]["name"]
  if e.get("ph") == "M" and e.get("name") == "thread_name":
    threads[(e["pid"], e["tid"])] = e["args"]["name"]
tpus = sorted(p for p, n in procs.items() if "TPU:" in n)
print("trace:", path.name, "events:", len(events))
print("devices:", [procs[p] for p in tpus])
print(
    "threads on first TPU:",
    sorted({n for (p, t), n in threads.items() if p == tpus[0]}),
)


def category(e):
  a = e.get("args", {})
  text = (
      " ".join(
          str(a.get(k, "")) for k in ("long_name", "hlo_category", "category")
      )
      + " "
      + e["name"]
  )
  t = text.lower()
  for key, words in (
      (
          "convolution/dot (MXU)",
          ("convolution", " dot(", "dot.", "dot_general"),
      ),
      ("copy/transpose/layout", ("copy", "transpose", "bitcast", "reshape")),
      (
          "gather/scatter/slice",
          ("gather", "scatter", "dynamic-slice", "dynamic_slice", "slice"),
      ),
      ("reduce", ("reduce",)),
      ("while/loop/control", ("while", "conditional", "call")),
      ("fusion (elementwise)", ("fusion",)),
  ):
    if any(w in t for w in words):
      return key
  return "other"


for pid in tpus[:2]:
  ops = [
      e
      for e in events
      if e.get("pid") == pid
      and e.get("ph") == "X"
      and threads.get((pid, e.get("tid")), "") == "XLA Ops"
  ]
  mods = [
      e
      for e in events
      if e.get("pid") == pid
      and e.get("ph") == "X"
      and threads.get((pid, e.get("tid")), "") == "XLA Modules"
  ]
  total = sum(e["dur"] for e in ops) / steps / 1000
  print(
      f"\n== {procs[pid]}: {len(ops)//steps} ops/step, op time"
      f" {total:.2f} ms/step, module time"
      f" {sum(e['dur'] for e in mods)/steps/1000:.2f} ms/step"
  )
  cats = collections.Counter()
  counts = collections.Counter()
  for e in ops:
    c = category(e)
    cats[c] += e["dur"]
    counts[c] += 1
  for c, d in cats.most_common():
    print(
        f"  {c:28s} {d/steps/1000:9.2f} ms/step  {counts[c]//steps:7d} ops/step"
    )
  names = collections.Counter()
  ncount = collections.Counter()
  for e in ops:
    n = re.sub(r"\.\d+$", "", e["name"])
    names[n] += e["dur"]
    ncount[n] += 1
  print("  top op names:")
  for n, d in names.most_common(12):
    print(f"    {n[:50]:50s} {d/steps/1000:8.2f} ms/step  x{ncount[n]//steps}")
