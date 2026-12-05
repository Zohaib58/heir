#!/usr/bin/env python3
"""Per-family table: same rules as family_decomp.py, but measured (recorded events) and recovered
(gap-assigned, estimated) time are kept separate, plus kernel counts. Median over steady steps.
Kernel count = scheduled ENTRY instructions of the family that are not trivial (bitcast, tuple, parameter, ...).
Recorded count = median per step of top-level recorded events of the family.
Usage: family_table.py <trace-dir> <op_rows.json> <hlo_stats.csv.gz> <out.json>

Original doc: Per-step, per-family device time on TPU:0 with missing trace events put back.
Each idle gap is assigned to the unrecorded non-trivial ops scheduled inside it (split by
output elements if several). Families:
  mac_wide    finite_field.py:625 fusions with >=40 operands (wide plaintext MAC + Barrett)
  ff625_other other finite_field.py:625 fusions (narrow MAC / modular reduce-select)
  then by hlo_stats category for the rest (rotation gathers, matrix unit, formatting, other vector, ...)
Output JSON: per-step family ms (median over steps), closure (sum vs step), recovered ms.
Usage: family_decomp.py <trace-dir> <op_rows.json> <hlo_stats.csv.gz> <out.json>
"""
import csv, gzip, json, math, statistics, sys, collections
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from xplane_hlo import hlo_modules
from hlo_between import entry_instrs
from jax._src.profiler import ProfileData

tdir, rows_p, st_p, out = (
    Path(sys.argv[1]),
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
)
R = json.load(open(rows_p))
meta = {
    r["name"]: (r["src"].split("/")[-1], r["n_operands"]) for r in R["rows"]
}
for n in R["never"]:
  meta[n["name"]] = (n["src"], n["n_operands"])
cat = {
    r["HLO op name"]: r["HLO op category"]
    for r in csv.DictReader(gzip.open(st_p, "rt"))
}


def family(name):
  src, nops = meta.get(name, ("", 0))
  if src.startswith("finite_field.py:625"):
    return "mac_wide" if nops >= 40 else "ff625_other"
  c = cat.get(name)
  if c is None:  # never recorded: infer from source
    if src.startswith("herot.py"):
      return "rotation"
    if src.startswith("util.py"):
      return "formatting"
    return "other_vector"
  if c == "custom fusion":
    return "rotation"
  if c in ("convolution fusion", "convolution", "output fusion"):
    return "matrix_unit"
  if c in ("data formatting", "copy", "transpose"):
    return "formatting"
  if c == "loop fusion":
    return "other_vector"
  return "other"


x = next(tdir.rglob("*.xplane.pb"))
_, sched, _ = entry_instrs(next(hlo_modules(str(x))))
pos = {i["name"]: k for k, i in enumerate(sched)}
size = {
    i["name"]: math.prod(i["shape"][1]) if i["shape"] and i["shape"][1] else 1
    for i in sched
}
TRIV = {
    "bitcast",
    "get-tuple-element",
    "tuple",
    "parameter",
    "constant",
    "custom-call",
    "after-all",
}
pd = ProfileData.from_file(str(x))
dev = next(p for p in pd.planes if p.name == "/device:TPU:0")
L = {l.name: sorted(l.events, key=lambda e: e.start_ns) for l in dev.lines}
nm = lambda e: e.name.split(" = ")[0].lstrip("%")
per_step = []
for m in L["XLA Modules"]:
  ops = [
      o
      for o in L["XLA Ops"]
      if m.start_ns <= o.start_ns and o.end_ns <= m.end_ns
  ]
  traced = {nm(o) for o in ops}
  fam = collections.Counter()
  meas = collections.Counter()
  recd = collections.Counter()
  nrec = collections.Counter()
  rec = 0.0
  missing = collections.Counter(
      family(i["name"])
      for i in sched
      if i["op"] not in TRIV and i["name"] not in traced
  )
  top, end = [], 0
  for o in ops:
    if o.start_ns >= end:
      top.append(o)
      end = o.end_ns
      fam[family(nm(o))] += o.duration_ns / 1e6
      meas[family(nm(o))] += o.duration_ns / 1e6
      nrec[family(nm(o))] += 1
    else:
      end = max(
          end, o.end_ns
      )  # nested op: time already counted in its parent top-level op
  recovered = 0.0
  unassigned = 0.0
  for a, b in zip(top, top[1:]):
    g = (b.start_ns - a.end_ns) / 1e6
    if g <= 0.001:
      unassigned += max(g, 0)
      continue
    pa, pb = pos.get(nm(a)), pos.get(nm(b))
    miss = (
        []
        if pa is None or pb is None
        else [
            i["name"]
            for i in sched[min(pa, pb) + 1 : max(pa, pb)]
            if i["name"] not in traced and i["op"] not in TRIV
        ]
    )
    if not miss:
      unassigned += g
      continue
    tot = sum(size[n] for n in miss)
    for n in miss:
      fam[family(n)] += g * size[n] / tot
      recd[family(n)] += g * size[n] / tot
    recovered += g
  step = m.duration_ns / 1e6
  per_step.append({
      "step_ms": step,
      "fam": dict(fam),
      "recovered_ms": recovered,
      "unassigned_ms": unassigned,
      "sum_ms": sum(fam.values()),
      "meas": dict(meas),
      "recd": dict(recd),
      "nrec": dict(nrec),
      "nmiss": dict(missing),
  })
mid = per_step[1:] or per_step
fams = sorted({k for s in mid for k in s["fam"]})
res = {
    "step_ms": statistics.median(s["step_ms"] for s in mid),
    "fam_ms": {
        k: statistics.median(s["fam"].get(k, 0) for s in mid) for k in fams
    },
    "recovered_total_ms": statistics.median(s["recovered_ms"] for s in mid),
    "unassigned_ms": statistics.median(s["unassigned_ms"] for s in mid),
    "closure": statistics.median(s["sum_ms"] / s["step_ms"] for s in mid),
    "measured_ms": {
        k: statistics.median(s["meas"].get(k, 0) for s in mid) for k in fams
    },
    "recovered_ms": {
        k: statistics.median(s["recd"].get(k, 0) for s in mid) for k in fams
    },
    "recorded_events": {
        k: statistics.median(s["nrec"].get(k, 0) for s in mid) for k in fams
    },
    "unrecorded_kernels": {
        k: statistics.median(s["nmiss"].get(k, 0) for s in mid) for k in fams
    },
    "kernels": dict(
        collections.Counter(
            family(i["name"]) for i in sched if i["op"] not in TRIV
        )
    ),
    "n_steps": len(mid),
}
json.dump(res, open(out, "w"))
print(out, round(res["step_ms"], 2), round(res["closure"], 4))
