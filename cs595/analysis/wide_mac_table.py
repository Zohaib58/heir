#!/usr/bin/env python3
"""Wide MAC profile of one server trace (TPU:0), median over steady steps (first step dropped).
Wide MAC = ENTRY fusion whose source line is finite_field.py:625 with >= 40 operands (same rule as
family_decomp.py, read here from the HloProto embedded in the trace).
Measured  = durations of recorded top-level 'XLA Ops' events.
Recovered = idle gaps between recorded ops assigned to the unrecorded ops scheduled inside them
            (same rule as family_decomp.py: split by output elements). Estimated, not measured.
Placement = operand bytes by memory space from the compiled HLO layouts (all wide kernels,
            recorded or not); trace-text placement for recorded kernels is reported as a cross-check.
Usage: wide_mac_table.py <trace-dir> <label> <images_per_chip>  -> one JSON line
"""
import collections, json, math, re, statistics, sys
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from xplane_hlo import fields, hlo_modules, packed_ints, shape
from hlo_between import entry_instrs, memspace
from jax._src.profiler import ProfileData

SZ = {
    "pred": 1,
    "s8": 1,
    "u8": 1,
    "s16": 2,
    "u16": 2,
    "bf16": 2,
    "f16": 2,
    "s32": 4,
    "u32": 4,
    "f32": 4,
    "s64": 8,
    "u64": 8,
    "f64": 8,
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
tdir, label, B = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
x = str(next(tdir.rglob("*.xplane.pb")))
blob = next(hlo_modules(x))
_, sched, has_sched = entry_instrs(blob)
mod = next(y for f, t, y in fields(blob) if f == 1)
entry_id = next(y for f, t, y in fields(mod) if f == 6)
info = {}
for f, t, c in fields(mod):
  if f != 3:
    continue
  if next((y for f2, t2, y in fields(c) if f2 == 5), None) != entry_id:
    continue
  for f2, t2, y in fields(c):
    if f2 != 2:
      continue
    d = {"ops": [], "src": "", "raw": b""}
    for f4, t4, z in fields(y):
      if f4 == 1:
        d["name"] = z.decode()
      elif f4 == 2:
        d["op"] = z.decode()
      elif f4 == 3:
        d["shape"] = shape(z)
        d["raw"] = z
      elif f4 == 35:
        d["id"] = z
      elif f4 == 36:
        d["ops"] += packed_ints(z) if t4 == 2 else [z]
      elif f4 == 7:
        p = {ff: yy for ff, tt, yy in fields(z)}
        d["src"] = (
            f"{(p.get(3) or b'').decode(errors='ignore').split('/')[-1]}:{p.get(4, '')}"
        )
    info[d["id"]] = d
byname = {d["name"]: d for d in info.values()}
wide = {
    d["name"]
    for d in info.values()
    if d.get("op") == "fusion"
    and d["src"].startswith("finite_field.py:625")
    and len(d["ops"]) >= 40
}


def nbytes(d):
  dt, dims = d["shape"]
  return SZ.get(dt, 4) * (math.prod(dims) if dims else 1)


place = collections.Counter()
for n in wide:
  for o in byname[n]["ops"]:
    p = info[o]
    if p["shape"][0] == "tuple":
      continue
    place[memspace(p["raw"])] += nbytes(p)
pos = {i["name"]: k for k, i in enumerate(sched)}
size = {
    i["name"]: math.prod(i["shape"][1]) if i["shape"] and i["shape"][1] else 1
    for i in sched
}

pd = ProfileData.from_file(x)
dev = next(p for p in pd.planes if p.name == "/device:TPU:0")
L = {l.name: sorted(l.events, key=lambda e: e.start_ns) for l in dev.lines}
nm = lambda e: e.name.split(" = ")[0].lstrip("%")
steps = []
for m in L["XLA Modules"]:
  ops = [
      o
      for o in L["XLA Ops"]
      if m.start_ns <= o.start_ns and o.end_ns <= m.end_ns
  ]
  traced = {nm(o) for o in ops}
  top, end = [], 0
  meas = 0.0
  nrec = 0
  tx = collections.Counter()
  for o in ops:
    if o.start_ns >= end:
      top.append(o)
      end = o.end_ns
      if nm(o) in wide:
        meas += o.duration_ns / 1e6
        nrec += 1
        rhs = o.name.split(" = ", 1)[-1]
        k = rhs.find(" fusion(")
        for dt, dims, lay in re.findall(
            r"(\w+)\[([\d,]*)\]\{([^}]*)\}", rhs[k:] if k >= 0 else ""
        ):
          b = SZ.get(dt, 4) * (
              math.prod(int(v) for v in dims.split(",") if v) if dims else 1
          )
          tx[
              "VMEM" if "S(1)" in lay else "SMEM" if "S(2)" in lay else "HBM"
          ] += b
    else:
      end = max(end, o.end_ns)
  rec = 0.0
  rec_all = 0.0
  for a, b in zip(top, top[1:]):
    g = (b.start_ns - a.end_ns) / 1e6
    if g <= 0.001:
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
      continue
    tot = sum(size[n] for n in miss)
    rec_all += g
    rec += sum(g * size[n] / tot for n in miss if n in wide)
  steps.append({
      "step_ms": m.duration_ns / 1e6,
      "meas": meas,
      "rec": rec,
      "rec_all": rec_all,
      "nrec": nrec,
      "nmiss": len(wide - traced),
      "tx": dict(tx),
  })
mid = steps[1:] or steps
med = lambda k: statistics.median(s[k] for s in mid)
s_ms = med("step_ms")
meas = med("meas")
rec = med("rec")
tot_place = sum(place.values())
txs = collections.Counter()
for s in mid:
  txs.update(s["tx"])
txt = sum(txs.values())
out = {
    "config": label,
    "images_per_chip": B,
    "n_steps": len(mid),
    "schedule_present": has_sched,
    "wide_kernels_per_step": len(wide),
    "wide_recorded_per_step_median": med("nrec"),
    "wide_missing_per_step_median": med("nmiss"),
    "step_ms": round(s_ms, 3),
    "wide_measured_ms_per_step": round(meas, 3),
    "wide_recovered_ms_per_step": round(rec, 3),
    "wide_total_ms_per_step": round(meas + rec, 3),
    "wide_ms_per_image": round((meas + rec) / B, 3),
    "wide_measured_ms_per_image": round(meas / B, 3),
    "device_ms_per_image": round(s_ms / B, 3),
    "wide_pct_of_device": round(100 * (meas + rec) / s_ms, 2),
    "all_recovered_ms_per_step": round(med("rec_all"), 3),
    "wide_in_bytes_MiB": round(tot_place / 2**20, 1),
    "wide_in_hbm_pct": (
        round(100 * place["HBM"] / tot_place, 1) if tot_place else None
    ),
    "wide_in_vmem_pct": (
        round(100 * place["VMEM"] / tot_place, 1) if tot_place else None
    ),
    "wide_in_smem_pct": (
        round(100 * place["SMEM"] / tot_place, 2) if tot_place else None
    ),
    "xcheck_trace_text_hbm_pct_recorded_only": (
        round(100 * txs["HBM"] / txt, 1) if txt else None
    ),
}
print(json.dumps(out))
