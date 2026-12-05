#!/usr/bin/env python3
"""Inspect one wide MAC fusion completely: its operands (producer, shape, source), its fused body,
and the full Python stack (from the HLO stack-frame index) of the ops inside it.
Usage: inspect_wide_kernel.py <trace-dir> <n_operands> [which=0]"""
import collections, sys
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from xplane_hlo import fields, hlo_modules, packed_ints, shape


def parse_module(x):
  top = next(hlo_modules(x))
  mod = next(y for f, t, y in fields(top) if f == 1)
  comps, byid, sfi = {}, {}, None
  for f, t, c in fields(mod):
    if f == 17:
      sfi = c
    if f != 3:
      continue
    cid, cname, ins = None, "", []
    for f2, t2, y in fields(c):
      if f2 == 1:
        cname = y.decode()
      elif f2 == 5:
        cid = y
      elif f2 == 2:
        d = {
            "ops": [],
            "called": [],
            "src": "",
            "op_name": "",
            "frame": 0,
            "pnum": None,
        }
        for f4, t4, z in fields(y):
          if f4 == 1:
            d["name"] = z.decode()
          elif f4 == 2:
            d["op"] = z.decode()
          elif f4 == 3:
            d["shape"] = shape(z)
          elif f4 == 9:
            d["pnum"] = z
          elif f4 == 35:
            d["id"] = z
          elif f4 == 36:
            d["ops"] += packed_ints(z) if t4 == 2 else [z]
          elif f4 == 38:
            d["called"] += packed_ints(z) if t4 == 2 else [z]
          elif f4 == 7:
            p = {ff: yy for ff, tt, yy in fields(z)}
            d["op_name"] = (p.get(2) or b"").decode(errors="ignore")
            d["src"] = (
                f"{(p.get(3) or b'').decode(errors='ignore').split('/')[-1]}:{p.get(4, '')}"
            )
            d["frame"] = p.get(15, 0) if isinstance(p.get(15, 0), int) else 0
        ins.append(d)
    comps[cid] = (cname, ins)
    for d in ins:
      byid[(cid, d["id"])] = d
  return comps, sfi


def stack_index(sfi):
  if sfi is None:
    return None
  files, funcs, locs, frames = [], [], [], []
  for f, t, v in fields(sfi):
    if f == 1:
      files.append(v.decode(errors="ignore"))
    elif f == 2:
      funcs.append(v.decode(errors="ignore"))
    elif f == 3:
      p = {ff: vv for ff, tt, vv in fields(v)}
      locs.append((p.get(1, 0), p.get(2, 0), p.get(3, 0)))
    elif f == 4:
      p = {ff: vv for ff, tt, vv in fields(v)}
      frames.append((p.get(1, 0), p.get(2, 0)))

  def stack(fid):
    out = []
    while fid:
      loc, parent = frames[fid - 1]
      fi, fu, line = locs[loc - 1]
      out.append(f"{files[fi - 1].split('/')[-1]}:{line} {funcs[fu - 1]}")
      fid = parent
    return out

  return stack


if __name__ == "__main__":
  tdir, nops = Path(sys.argv[1]), int(sys.argv[2])
  which = int(sys.argv[3]) if len(sys.argv) > 3 else 0
  x = str(next(tdir.rglob("*.xplane.pb")))
  comps, sfi = parse_module(x)
  stack = stack_index(sfi)
  print("stack-frame index present:", sfi is not None)
  allins = [(cid, d) for cid, (_, ins) in comps.items() for d in ins]
  entry_cid = max(
      comps, key=lambda c: len(comps[c][1])
  )  # ENTRY is the largest computation
  entry = {d["id"]: d for d in comps[entry_cid][1]}
  wide = [
      d
      for d in comps[entry_cid][1]
      if d.get("op") == "fusion"
      and d["src"].startswith("finite_field.py:625")
      and len(d["ops"]) == nops
  ]
  print(
      f"{len(wide)} wide fusions with {nops} operands in ENTRY"
      f" ({comps[entry_cid][0]})"
  )
  k = wide[which]
  print("kernel:", k["name"], "out", k["shape"])
  print(
      "\n== operands (deduplicated?)",
      len(k["ops"]),
      "unique",
      len(set(k["ops"])),
  )
  grp = collections.Counter()
  for oid in k["ops"]:
    p = entry[oid]
    # look through copies/bitcasts to the real producer
    q = p
    hops = []
    while (
        q["op"]
        in ("copy-done", "copy-start", "bitcast", "get-tuple-element", "copy")
        and q["ops"]
    ):
      hops.append(q["op"])
      q = entry[q["ops"][0]]
    grp[(p["shape"][0], tuple(p["shape"][1]), q["op"], q["src"])] += 1
  for (dt, dims, op, src), n in sorted(grp.items(), key=lambda z: -z[1]):
    print(f"  {n:3d} x {dt}{list(dims)}  producer={op:20s} src={src}")
  body = comps[k["called"][0]][1]
  print("\n== fused body:", len(body), "instructions")
  print(
      "  ops:", dict(collections.Counter(d["op"] for d in body).most_common())
  )
  params = sorted(
      [d for d in body if d["op"] == "parameter"], key=lambda d: d["pnum"] or 0
  )
  users = collections.defaultdict(list)
  bid = {d["id"]: d for d in body}
  for d in body:
    for o in d["ops"]:
      users[o].append(d)
  print("\n== parameter -> first consumer (shape, consumer op @ source)")
  role = collections.Counter()
  for p in params:
    u = users[p["id"]]
    desc = sorted({f"{v['op']}@{v['src']}" for v in u})
    role[(p["shape"][0], tuple(p["shape"][1]), tuple(desc))] += 1
  for (dt, dims, desc), n in sorted(role.items(), key=lambda z: -z[1]):
    print(f"  {n:3d} x {dt}{list(dims)} -> {', '.join(desc)[:160]}")
  print("\n== source lines inside body (non-param):")
  print(
      "  ",
      collections.Counter(
          d["src"] for d in body if d["op"] not in ("parameter", "constant")
      ).most_common(12),
  )
  if stack:
    frames = collections.Counter()
    for d in body:
      if d["frame"]:
        frames[tuple(stack(d["frame"]))] += 1
    prog = collections.Counter()
    for st, n in frames.items():
      for s in st:
        if "_raw_compiled.py" in s:
          prog[s] += n
    print(
        "\n== generated-program lines referenced by body ops (count of ops):",
        len(prog),
    )
    for s, n in sorted(
        prog.items(), key=lambda z: int(z[0].split(":")[1].split()[0])
    ):
      print("  ", n, s)
    st = next(iter(frames))
    print("\n== example full stack:", " <- ".join(st))
  print(
      "\n== op_name examples:",
      sorted({d["op_name"] for d in body if d["op"] == "multiply"})[:5],
  )
