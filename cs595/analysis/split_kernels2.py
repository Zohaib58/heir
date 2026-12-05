#!/usr/bin/env python3
"""Per-kernel table for one server trace, with every kernel tied back to the HEIR program.

For the median-free mean over steady steps (first step dropped):
  * every non-trivial ENTRY instruction (kernel): source line, opcode, family, stage, output bytes
    and memory space (from the compiled HLO layouts), measured time per step (recorded events),
    recovered time per step (idle gaps assigned to unrecorded kernels, split by output elements:
    an estimate), and XProf's per-op HBM bytes (hlo_stats 'HBM BW' x self time; recorded ops only;
    XProf's accounting, not a hardware counter).
  * MAC kernels = fusions that consume prepared plaintexts (outputs of the 16-bit plaintext split
    fusion whose inputs are ENTRY parameters). ENTRY parameter k = static arg k-1 (validated:
    every MAC's plaintexts must fall in one HEIR layer). Each MAC is mapped to the HEIR add tree(s)
    its plaintexts come from (trees rebuilt from the generated Python by single-use traversal).
  * stage of a kernel = max stage of its operands; a MAC's stage = its HEIR layer. So stage k holds
    layer k's MACs and everything after them up to layer k+1's MACs (rotations, rescale, square).
  * partial sums = MAC outputs consumed by another MAC; prefetches (copy-start) classified by what
    they copy.
Usage: split_kernels.py <trace-dir> <generated_program.py> <hlo_stats.csv.gz> <label> <out.json>
"""
import collections, csv, gzip, json, math, os, re, statistics, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xplane_hlo import fields, hlo_modules, packed_ints, shape
from hlo_between import entry_instrs, memspace
from jax._src.profiler import ProfileData

tdir, prog, stats_p, label, out_p = (
    Path(sys.argv[1]),
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    sys.argv[5],
)
SZ = {
    "pred": 1,
    "s8": 1,
    "u8": 1,
    "s16": 2,
    "u16": 2,
    "bf16": 2,
    "s32": 4,
    "u32": 4,
    "f32": 4,
    "s64": 8,
    "u64": 8,
}
TRIV = {
    "bitcast",
    "get-tuple-element",
    "tuple",
    "parameter",
    "constant",
    "after-all",
    "opt-barrier",
}

# ---------- HEIR program: static index -> prepared name, prepared -> layer, prepared -> tree ----------
src = open(prog).read().splitlines()
start = next(i for i, l in enumerate(src) if "def _compiled_region_0_raw(" in l)
static = {}
defs = {}
uses = collections.Counter()
layer_of_line = {}
acts = []
MUL = re.compile(r"\s*(\w+) = \w+\._mul_array\((\w+), (\w+)\)\s*$")
ADD = re.compile(r"\s*(\w+) = \w+\._add_array\((\w+), (\w+)\)\s*$")
for i in range(start, len(src)):
  l = src[i]
  if (
      i > start
      and l.strip()
      and (len(l) - len(l.lstrip()))
      <= (len(src[start]) - len(src[start].lstrip()))
  ):
    break
  m = re.match(
      r"\s*(_region_0_prepared_\d+) = _region_0_static_args_in\[(\d+)\]", l
  )
  if m:
    static[int(m.group(2))] = m.group(1)
    continue
  if "_hemul_no_relin_array(" in l:
    acts.append(i)
  m = MUL.match(l)
  if m:
    defs[m.group(1)] = ("mul", [m.group(2)], m.group(3), i)
    uses[m.group(2)] += 1
    continue
  m = ADD.match(l)
  if m:
    defs[m.group(1)] = ("add", [m.group(2), m.group(3)], None, i)
    uses[m.group(2)] += 1
    uses[m.group(3)] += 1
    continue
  lhs = l.split(" = ", 1)
  if len(lhs) == 2:
    for v in re.findall(r"_region_0_value_\d+", lhs[1]):
      uses[v] += 1
layer = lambda line: 1 + sum(a < line for a in acts)
internal = lambda v: v in defs and defs[v][0] == "add" and uses[v] == 1
child = {
    a for v, d in defs.items() if d[0] == "add" for a in d[1] if internal(a)
}
pt_tree = {}
trees = {}
for v, d in defs.items():
  if d[0] != "add" or v in child:
    continue
  stack, pts = [v], []
  while stack:
    x = stack.pop()
    for a in defs[x][1]:
      if internal(a):
        stack.append(a)
      elif a in defs and defs[a][0] == "mul":
        pts.append(defs[a][2])
  if len(pts) >= 2:
    trees[v] = {"terms": len(pts), "layer": layer(defs[v][3])}
    for p in pts:
      pt_tree[p] = v
pt_layer = {d[2]: layer(d[3]) for v, d in defs.items() if d[0] == "mul"}
ct_trees = collections.defaultdict(set)
for v in trees:
  stack = [v]
  while stack:
    x_ = stack.pop()
    for a_ in defs[x_][1]:
      if internal(a_):
        stack.append(a_)
      elif a_ in defs and defs[a_][0] == "mul":
        ct_trees[defs[a_][1][0]].add(v)
heir = {
    "products": sum(1 for d in defs.values() if d[0] == "mul"),
    "products_in_trees": sum(t["terms"] for t in trees.values()),
    "tree_widths": sorted(t["terms"] for t in trees.values()),
    "tree_layers": [
        trees[v]["layer"] for v in sorted(trees, key=lambda v: defs[v][3])
    ],
    "roots_multi_use": sum(1 for v in trees if uses[v] > 1),
    "ct_operands": len(ct_trees),
    "ct_sharing_hist": dict(
        collections.Counter(len(t) for t in ct_trees.values())
    ),
    "max_ct_sharing": max((len(t) for t in ct_trees.values()), default=0),
}

# ---------- compiled HLO ----------
x = str(next(tdir.rglob("*.xplane.pb")))
blob = next(hlo_modules(x))
_, sched, _ = entry_instrs(blob)
mod = next(y for f, t, y in fields(blob) if f == 1)
eid = next(y for f, t, y in fields(mod) if f == 6)
E = {}
for f, t, c in fields(mod):
  if f != 3 or next((y for f2, t2, y in fields(c) if f2 == 5), None) != eid:
    continue
  for f2, t2, y in fields(c):
    if f2 != 2:
      continue
    d = {"ops": [], "src": "", "raw": b"", "pnum": 0}
    for f4, t4, z in fields(y):
      if f4 == 1:
        d["name"] = z.decode()
      elif f4 == 2:
        d["op"] = z.decode()
      elif f4 == 3:
        d["shape"] = shape(z)
        d["raw"] = z
      elif f4 == 9:
        d["pnum"] = z
      elif f4 == 35:
        d["id"] = z
      elif f4 == 36:
        d["ops"] += packed_ints(z) if t4 == 2 else [z]
      elif f4 == 7:
        p = {ff: yy for ff, tt, yy in fields(z)}
        d["src"] = (
            f"{(p.get(3) or b'').decode(errors='ignore').split('/')[-1]}:{p.get(4, '')}"
        )
    E[d["id"]] = d
byname = {d["name"]: d for d in E.values()}


def nbytes(d):
  if d["shape"][0] == "tuple":
    return 0
  return SZ.get(d["shape"][0], 4) * (
      math.prod(d["shape"][1]) if d["shape"][1] else 1
  )


def thru(d):
  while d["op"] in ("copy-done", "copy-start", "bitcast", "copy") and d["ops"]:
    d = E[d["ops"][0]]
  return d


ptsplit = {
    d["id"]
    for d in E.values()
    if d.get("op") == "fusion"
    and d["src"] == "ptct_mul.py:188"
    and d["ops"]
    and all(thru(E[o])["op"] == "parameter" for o in d["ops"])
}
mac = {}
bad_layer = 0
for d in E.values():
  if d.get("op") != "fusion":
    continue
  pts = []
  for o in d["ops"]:
    q = thru(E[o])
    if q["op"] == "get-tuple-element" and E[q["ops"][0]]["id"] in ptsplit:
      for po in E[q["ops"][0]]["ops"]:
        pq = thru(E[po])
        pts.append(static.get(pq["pnum"] - 1, "?"))
  if not pts:
    continue
  pts = sorted(set(pts))
  lays = {pt_layer.get(p) for p in pts}
  if len(lays) != 1 or None in lays:
    bad_layer += 1
  tr = collections.Counter(pt_tree.get(p, "none") for p in pts)
  mac[d["name"]] = {
      "layer": min(l for l in lays if l) if any(lays) else None,
      "terms": len(pts),
      "trees": dict(tr),
      "n_operands": len(d["ops"]),
      "pts": pts,
  }
# stages
order = [i["name"] for i in sched]
stage = {}
for n in order:
  d = byname.get(n)
  if d is None:
    continue
  if n in mac:
    stage[n] = mac[n]["layer"]
    continue
  s = 0
  for o in d["ops"]:
    s = max(s, stage.get(E[o]["name"], 0))
  stage[n] = s
PASS = (
    "copy-start",
    "copy-done",
    "bitcast",
    "get-tuple-element",
    "tuple",
    "opt-barrier",
    "copy",
)


def from_mac(o):
  q = E[o]
  while q["op"] in PASS and q["ops"]:
    q = E[q["ops"][0]]
  return q["name"] in mac


combine = {
    d["name"]
    for d in E.values()
    if d.get("op") == "fusion"
    and d["name"] not in mac
    and d["id"] not in ptsplit
    and any(from_mac(o) for o in d["ops"])
}


def family(d):
  n, s = d["name"], d["src"].split(":")[0]
  if n in mac:
    return "mac"
  if n in combine:
    return (
        "mac_combine"
        if sum(from_mac(o) for o in d["ops"]) >= 2
        or s in ("finite_field.py", "headd.py")
        else "after_mac:" + s.split(".")[0]
    )
  if d["id"] in ptsplit:
    return "pt_split"
  if d["op"] in (
      "copy-start",
      "copy-done",
      "copy",
      "slice-start",
      "slice-done",
  ):
    return "transfer"
  if d["op"] == "custom-call":
    return "custom_call"
  if s == "util.py":
    return "ntt"
  if s in ("herot.py", "bconv.py"):
    return "rotation_keyswitch"
  if s == "hemul.py":
    return "ct_mult_relin"
  if s == "rescale.py":
    return "rescale"
  if s == "finite_field.py":
    return "modular_other"
  if s in ("headd.py", "ptct_mul.py"):
    return "add_or_mul_other"
  return "other"


# ---------- trace timing ----------
pd = ProfileData.from_file(x)
dev = next(p for p in pd.planes if p.name == "/device:TPU:0")
L = {l.name: sorted(l.events, key=lambda e: e.start_ns) for l in dev.lines}
nm = lambda e: e.name.split(" = ")[0].lstrip("%")
pos = {n: k for k, n in enumerate(order)}
size = {
    i["name"]: math.prod(i["shape"][1]) if i["shape"] and i["shape"][1] else 1
    for i in sched
}
steps = []
for m in L["XLA Modules"]:
  ops = [
      o
      for o in L["XLA Ops"]
      if m.start_ns <= o.start_ns and o.end_ns <= m.end_ns
  ]
  traced = {nm(o) for o in ops}
  top = []
  end = 0
  meas = collections.Counter()
  first = {}
  last = {}
  for o in ops:
    if o.start_ns >= end:
      top.append(o)
      end = o.end_ns
      meas[nm(o)] += o.duration_ns / 1e6
      first.setdefault(nm(o), o.start_ns)
      last[nm(o)] = o.end_ns
    else:
      end = max(end, o.end_ns)
  rec = collections.Counter()
  for a, b in zip(top, top[1:]):
    g = (b.start_ns - a.end_ns) / 1e6
    if g <= 0.001:
      continue
    pa, pb = pos.get(nm(a)), pos.get(nm(b))
    miss = (
        []
        if pa is None or pb is None
        else [
            n
            for n in order[min(pa, pb) + 1 : max(pa, pb)]
            if n not in traced
            and byname[n]["op"] not in TRIV
            and byname[n]["op"] != "custom-call"
        ]
    )
    if not miss:
      continue
    tot = sum(size[n] for n in miss)
    for n in miss:
      rec[n] += g * size[n] / tot
  steps.append({
      "step": m.duration_ns / 1e6,
      "meas": meas,
      "rec": rec,
      "t0": m.start_ns,
      "first": first,
      "last": last,
  })
mid = steps[1:] or steps
avg = lambda key, n: statistics.mean(s[key].get(n, 0) for s in mid)

# ---------- XProf hlo_stats HBM bytes (recorded ops) ----------
hbm = {}
for r in csv.DictReader(gzip.open(stats_p, "rt")):
  try:
    occ = float(r["#Occurrences"]) or 1
    t_us = float(r["Total self time (us)"]) / occ
    hbm[r["HLO op name"]] = {
        "hbm_gib_per_occ": float(r["HBM BW (GiB/s)"] or 0) * t_us / 1e6,
        "mem_gib_per_occ": (
            float(r["Measured memory BW (GiB/s)"] or 0) * t_us / 1e6
        ),
        "dma_stall_pct": float(r["%time stalled by DMA"] or 0),
        "occ": occ,
        "bound_by": r["Bound by"],
    }
  except (ValueError, KeyError):
    pass
n_steps_profiled = (
    max(1, round(statistics.median(v["occ"] for v in hbm.values())))
    if hbm
    else 1
)

# ---------- kernels ----------
consumers = collections.defaultdict(list)
for d in E.values():
  for o in d["ops"]:
    consumers[o].append(d)
kernels = []
for n in order:
  d = byname[n]
  if d["op"] in TRIV:
    continue
  h = hbm.get(n, {})
  occ = h.get("occ", 0)
  kernels.append({
      "name": n,
      "op": d["op"],
      "src": d["src"],
      "family": family(d),
      "stage": stage.get(n, 0),
      "pos": pos[n],
      "n_operands": len(d["ops"]),
      "out_bytes": nbytes(d),
      "out_space": memspace(d["raw"]),
      "meas_ms": avg("meas", n),
      "rec_ms": avg("rec", n),
      "hbm_gib": h.get("hbm_gib_per_occ"),
      "mem_gib": h.get("mem_gib_per_occ"),
      "dma_stall_pct": h.get("dma_stall_pct"),
      "bound_by": h.get("bound_by"),
      **({"mac": mac[n]} if n in mac else {}),
  })
# operand placement of MAC kernels
for k in kernels:
  if k["family"] != "mac":
    continue
  d = byname[k["name"]]
  pl = collections.Counter()
  for o in d["ops"]:
    p = E[o]
    if p["shape"][0] != "tuple":
      pl[memspace(p["raw"])] += nbytes(p)
  k["in_bytes"] = dict(pl)
  cls = collections.defaultdict(collections.Counter)
  cts = []
  for o in d["ops"]:
    p = E[o]
    if p["shape"][0] == "tuple":
      continue
    q = thru(p)
    b = nbytes(p)
    sp = memspace(p["raw"])
    if q["op"] == "get-tuple-element" and E[q["ops"][0]]["id"] in ptsplit:
      c = "pt"
    elif from_mac(o):
      c = "partial"
    elif b < 2**20:
      c = "const"
    else:
      c = "ct"
      base = q if q["op"] != "get-tuple-element" else E[q["ops"][0]]
      cts.append([base["id"], sp, b])
    cls[c][sp] += b
  k["in_by_class"] = {c: dict(v) for c, v in cls.items()}
  k["ct_operands"] = cts


# MAC outputs: where they go, size, space, lifetime
def out_arrays(d):
  if d["shape"][0] != "tuple":
    return [d]
  return [c for c in consumers[d["id"]] if c["op"] == "get-tuple-element"]


macout = []
for n, m_ in mac.items():
  d = byname[n]
  arrs = out_arrays(d)
  cons = []
  stack = list(consumers[d["id"]])
  seen = set()
  evicted = False
  while stack:
    c = stack.pop()
    if c["id"] in seen:
      continue
    seen.add(c["id"])
    if c["op"] == "copy-start":
      evicted = True
    if c["op"] in PASS:
      stack += consumers[c["id"]]
      continue
    cons.append(c)
  lt = []
  for s_ in mid:
    if n in s_["last"]:
      st = [s_["first"][c["name"]] for c in cons if c["name"] in s_["first"]]
      if st:
        lt.append((max(st) - s_["last"][n]) / 1e6)
  macout.append({
      "producer": n,
      "layer": m_["layer"],
      "terms": m_["terms"],
      "bytes": sum(nbytes(a) for a in arrs),
      "space": sorted({memspace(a["raw"]) for a in arrs}),
      "consumer_families": dict(collections.Counter(family(c) for c in cons)),
      "life_kernels": (
          max([pos[c["name"]] for c in cons if c["name"] in pos] or [pos[n]])
          - pos[n]
      ),
      "life_ms": statistics.mean(lt) if lt else None,
      "copied_out": evicted,
  })
# partial sums: MAC outputs feeding MACs
psums = []
for n, m_ in mac.items():
  d = byname[n]
  cons = []
  stack = list(consumers[d["id"]])
  seen = set()
  while stack:
    c = stack.pop()
    if c["id"] in seen:
      continue
    seen.add(c["id"])
    if c["op"] in (
        "copy-start",
        "copy-done",
        "bitcast",
        "get-tuple-element",
        "tuple",
        "opt-barrier",
        "copy",
    ):
      stack += consumers[c["id"]]
      continue
    cons.append(c)
  macc = [c for c in cons if c["name"] in mac]
  evicted = any(c["op"] == "copy-start" for c in consumers[d["id"]])
  if macc:
    life_pos = max(pos[c["name"]] for c in macc) - pos[n]
    lt = []
    for s in mid:
      if n in s["last"]:
        ends = [s["first"][c["name"]] for c in macc if c["name"] in s["first"]]
        if ends:
          lt.append((max(ends) - s["last"][n]) / 1e6)
    psums.append({
        "producer": n,
        "layer": m_["layer"],
        "bytes": nbytes(d),
        "space": memspace(d["raw"]),
        "consumers": len(macc),
        "life_kernels": life_pos,
        "life_ms": statistics.mean(lt) if lt else None,
        "copied_out": evicted,
    })
# prefetches
pref = []
for d in E.values():
  if d.get("op") != "copy-start":
    continue
  srcd = E[d["ops"][0]]
  q = thru(srcd)
  if q["op"] == "parameter":
    kind = (
        "plaintext_param"
        if any(c["id"] in ptsplit for c in consumers[d["id"]] for _ in [0])
        else "param"
    )
    name_static = static.get(q["pnum"] - 1, "")
    kind = (
        "plaintext_param"
        if name_static.startswith("_region_0_prepared")
        else ("input_ct" if q["pnum"] == 0 else "param_other")
    )
  elif q["name"] in mac:
    kind = "mac_output"
  elif q["id"] in ptsplit or (
      q["op"] == "get-tuple-element" and E[q["ops"][0]]["id"] in ptsplit
  ):
    kind = "plaintext_split"
  else:
    kind = "kernel_output:" + family(
        q if q["op"] != "get-tuple-element" else E[q["ops"][0]]
    )
  pref.append({
      "name": d["name"],
      "src_id": q["id"],
      "kind": kind,
      "bytes": nbytes(srcd) if srcd["shape"][0] != "tuple" else 0,
      "dst_space": memspace(d["raw"]) if d["shape"][0] != "tuple" else None,
      "stage": stage.get(d["name"], 0),
  })
reload = collections.Counter(p["src_id"] for p in pref)
res = {
    "label": label,
    "steps_ms": [s["step"] for s in mid],
    "step_ms": statistics.mean(s["step"] for s in mid),
    "n_steps_profiled": n_steps_profiled,
    "heir": heir,
    "n_entry_instrs": len(order),
    "mac_layer_violations": bad_layer,
    "trees": {k: v for k, v in trees.items()},
    "kernels": kernels,
    "partial_sums": psums,
    "mac_outputs": macout,
    "prefetches": pref,
    "prefetch_reloads": {
        "buffers": len(reload),
        "copies": sum(reload.values()),
        "buffers_copied_more_than_once": sum(
            1 for v in reload.values() if v > 1
        ),
        "extra_copies": sum(v - 1 for v in reload.values()),
    },
}
json.dump(res, open(out_p, "w"))
print(
    label,
    "kernels",
    len(kernels),
    "macs",
    len(mac),
    "layer violations",
    bad_layer,
    "step",
    round(res["step_ms"], 2),
)
