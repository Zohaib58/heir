#!/usr/bin/env python3
"""Summarize the plaintext multiply-accumulate (MAC) kernels in one server trace (TPU:0).

For the median steady step: step time, time in finite_field.py:625 fusions split by width
(wide >= 40 operands, mid 12-39, narrow < 12), each group's input bytes by memory space
(parsed from the operand layouts in the op text: S(1) = VMEM, else HBM), and idle time
(gaps between recorded top-level ops, i.e. possibly unrecorded ops).
Usage: mac_trace_summary.py <trace-dir> [label]   -> one JSON line
"""
import collections, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from xplane_hlo import fields, hlo_modules, packed_ints
from jax._src.profiler import ProfileData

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
tdir = Path(sys.argv[1])
label = sys.argv[2] if len(sys.argv) > 2 else str(tdir)
x = str(next(tdir.rglob("*.xplane.pb")))
meta = {}
for f, t, mod in fields(next(hlo_modules(x))):
  if f != 1:
    continue
  for f2, t2, comp in fields(mod):
    if f2 != 3:
      continue
    for f3, t3, ins in fields(comp):
      if f3 != 2:
        continue
      name = src = ""
      nops = 0
      for f4, t4, y in fields(ins):
        if f4 == 1:
          name = y.decode()
        elif f4 == 36:
          nops += len(packed_ints(y)) if t4 == 2 else 1
        elif f4 == 7:
          p = {ff: yy for ff, tt, yy in fields(y)}
          src = (
              f"{(p.get(3) or b'').decode(errors='ignore').split('/')[-1]}:{p.get(4, '')}"
          )
      meta[name] = (src, nops)
pd = ProfileData.from_file(x)
dev = next(p for p in pd.planes if p.name == "/device:TPU:0")
L = {l.name: sorted(l.events, key=lambda e: e.start_ns) for l in dev.lines}
mods = L["XLA Modules"]
steps = []
for m in mods:
  ops = [
      o
      for o in L["XLA Ops"]
      if m.start_ns <= o.start_ns and o.end_ns <= m.end_ns
  ]
  top, end = [], 0
  for o in ops:
    if o.start_ns >= end:
      top.append(o)
      end = o.end_ns
    else:
      end = max(end, o.end_ns)
  grp = collections.defaultdict(
      lambda: {"ms": 0.0, "n": 0, "hbm": 0, "vmem": 0}
  )
  for o in top:
    n = o.name.split(" = ")[0].lstrip("%")
    src, nops = meta.get(n, ("", 0))
    if not src.startswith("finite_field.py:625"):
      g = "other"
    else:
      g = (
          "mac_wide"
          if nops >= 40
          else "mac_mid"
          if nops >= 12
          else "ff625_narrow"
      )
    d = grp[g]
    d["ms"] += o.duration_ns / 1e6
    d["n"] += 1
    if g != "other":
      rhs = o.name.split(" = ", 1)[-1]
      k = rhs.find(" fusion(")
      for dt, dims, lay in re.findall(
          r"(\w+)\[([\d,]*)\]\{([^}]*)\}", rhs[k:] if k >= 0 else ""
      ):
        b = (
            SZ.get(dt, 4) * math.prod(int(v) for v in dims.split(",") if v)
            if dims
            else SZ.get(dt, 4)
        )
        if "S(1)" in lay:
          d["vmem"] += b
        elif "S(2)" not in lay:
          d["hbm"] += b
  idle = sum(max(0, b.start_ns - a.end_ns) for a, b in zip(top, top[1:])) / 1e6
  steps.append({
      "step_ms": m.duration_ns / 1e6,
      "idle_ms": idle,
      "groups": {k: dict(v) for k, v in grp.items()},
  })
s = sorted(steps[1:] or steps, key=lambda r: r["step_ms"])[
    len(steps[1:] or steps) // 2
]
out = {"label": label, "step_ms": s["step_ms"], "idle_ms": s["idle_ms"]}
for g, d in s["groups"].items():
  out[g] = {
      "ms": round(d["ms"], 2),
      "n": d["n"],
      "in_hbm_share": (
          round(d["hbm"] / max(1, d["hbm"] + d["vmem"]), 3)
          if g != "other"
          else None
      ),
  }
print(json.dumps(out))
