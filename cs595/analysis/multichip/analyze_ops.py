"""Group one device's XLA ops by HLO signature; show where time goes."""

import collections, gzip, json, re, sys
from pathlib import Path

root, steps, prefix = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
events = json.load(gzip.open(next(root.rglob("*.trace.json.gz")), "rt"))[
    "traceEvents"
]
procs = {
    e["pid"]: e["args"]["name"]
    for e in events
    if e.get("ph") == "M" and e.get("name") == "process_name"
}
threads = {
    (e["pid"], e["tid"]): e["args"]["name"]
    for e in events
    if e.get("ph") == "M" and e.get("name") == "thread_name"
}
pid = min(p for p, n in procs.items() if "TPU:0" in n)
ops = [
    e
    for e in events
    if e.get("pid") == pid
    and e.get("ph") == "X"
    and threads.get((pid, e["tid"])) == "XLA Ops"
    and e["name"] != "while"
]
if ops:
  print("arg keys of an op:", sorted(ops[0].get("args", {}).keys()))


def sig(e):
  a = e.get("args", {})
  t = a.get("long_name", "") or ""
  t = re.sub(r"%[\w.\-]+", "%", t)  # drop value names
  t = re.sub(r"\{[^}]*\}", "", t)  # drop layouts
  return re.sub(r"\.\d+", "", e["name"]) + " :: " + t[:260]


groups, counts = collections.Counter(), collections.Counter()
for e in ops:
  if not re.sub(r"\.\d+$", "", e["name"]).startswith(prefix):
    continue
  s = sig(e)
  groups[s] += e["dur"]
  counts[s] += 1
total = sum(groups.values())
print(
    f"{prefix}*: {total/steps/1000:.2f} ms/step in"
    f" {sum(counts.values())//steps} ops/step; top signatures:"
)
for s, d in groups.most_common(10):
  print(
      f"\n  {d/steps/1000:7.2f} ms/step  x{counts[s]//steps:5d}  avg"
      f" {d/counts[s]:7.1f} us\n    {s}"
  )
