"""Ops consuming many [64,128,L] plaintext operands: count, time, operand count, flops/bytes."""

import collections, gzip, json, re, sys
from pathlib import Path

root, steps = Path(sys.argv[1]), int(sys.argv[2])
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
rows = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
for e in events:
  if (
      e.get("pid") != pid
      or e.get("ph") != "X"
      or threads.get((pid, e["tid"])) != "XLA Ops"
  ):
    continue
  a = e.get("args", {})
  t = a.get("long_name", "")
  m = re.match(r"\s*%\S+ = (.*?) fusion\((.*)\), kind=(\w+)", t)
  if not m:
    continue
  n_pt = len(re.findall(r"u32\[64,128,\d+\]", m.group(2)))
  if n_pt < 8:
    continue
  key = (
      re.sub(r"\.\d+$", "", e["name"]),
      re.sub(r"\{[^}]*\}", "", m.group(1)),
      m.group(3),
  )
  r = rows[key]
  r[0] += 1
  r[1] += e["dur"]
  r[2] = max(r[2], n_pt)
  r[3] += float(a.get("model_flops", 0) or 0)
  r[4] += float(a.get("bytes_accessed", 0) or 0)
print("ops with >= 8 [64,128,L] operands (per step):")
for key, (n, d, npt, fl, by) in sorted(rows.items(), key=lambda kv: -kv[1][1])[
    :8
]:
  print(
      f"  {d/steps/1000:7.2f} ms  x{n//steps:4d}  avg {d/n:8.1f} us  ~{npt} pt"
      f" operands  GB/s={by/(d*1e-6)/1e9 if d else 0:6.1f}  {key[0]} ->"
      f" {key[1][:60]} ({key[2]})"
  )
