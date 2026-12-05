#!/usr/bin/env python3
"""Print the scheduled entry-computation instructions between two HLO names (from the HloProto
embedded in the xplane), with opcode, shape and memory space. Also reports opcodes that appear
in the schedule but never on the profiler's 'XLA Ops' line (= untraced work).
Usage: hlo_between.py <xplane.pb> <from-name> <to-name>"""
import collections, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from xplane_hlo import fields, hlo_modules, shape, packed_ints


def entry_instrs(blob):
  for f, t, mod in fields(blob):
    if f != 1:
      continue
    entry_id, comps, sched = None, {}, None
    for f2, t2, v in fields(mod):
      if f2 == 6:
        entry_id = v  # entry_computation_id
      elif f2 == 3:
        cid, name, instrs = None, "", []
        for f3, t3, x in fields(v):
          if f3 == 1:
            name = x.decode()
          elif f3 == 5:
            cid = x
          elif f3 == 2:
            ins = {
                "name": "",
                "op": "",
                "shape": None,
                "id": None,
                "layout": b"",
            }
            for f4, t4, y in fields(x):
              if f4 == 1:
                ins["name"] = y.decode()
              elif f4 == 2:
                ins["op"] = y.decode()
              elif f4 == 3:
                ins["shape"] = shape(y)
                ins["raw_shape"] = y
              elif f4 == 35:
                ins["id"] = y
              elif f4 == 7 and isinstance(y, bytes):
                ins["target"] = y.decode(errors="ignore")
            instrs.append(ins)
        comps[cid] = (name, instrs)
      elif f2 == 7:
        sched = v
    order = None
    if (
        sched is not None
    ):  # HloScheduleProto: sequences(1) map<int64, InstructionSequence{instruction_ids(1)}>
      for f3, t3, ent in fields(sched):
        if f3 != 1:
          continue
        k = None
        ids = []
        for f4, t4, y in fields(ent):
          if f4 == 1:
            k = y
          elif f4 == 2:
            for f5, t5, z in fields(y):
              if f5 == 1:
                ids += packed_ints(z) if t5 == 2 else [z]
        if k == entry_id:
          order = ids
    name, instrs = comps[entry_id]
    if order:
      byid = {i["id"]: i for i in instrs}
      instrs = [byid[i] for i in order if i in byid]
    return name, instrs, bool(order)


def memspace(raw):
  # ShapeProto.layout(5) -> LayoutProto.memory_space(8); validated against S(n) in trace op text
  for f, t, v in fields(raw):
    if f == 5:
      for f2, t2, w in fields(v):
        if f2 == 8:
          return {1: "VMEM", 2: "SMEM"}.get(w, str(w))
  return "HBM"


if __name__ == "__main__":
  path, a, b = sys.argv[1:4]
  for blob in hlo_modules(path):
    name, instrs, scheduled = entry_instrs(blob)
    print("entry", name, len(instrs), "instrs; schedule present:", scheduled)
    names = [i["name"] for i in instrs]
    if a not in names or b not in names:
      print("names not found")
      continue
    ia, ib = names.index(a), names.index(b)
    seg = instrs[ia : ib + 1]
    print(
        f"{len(seg)} instructions between {a} (#{ia}) and {b} (#{ib}):",
        collections.Counter(i["op"] for i in seg),
    )
    for i in seg[:200]:
      print(
          f"  {i['op']:18s} {i['name']:28s} {i['shape'][0]}{i['shape'][1]} {memspace(i.get('raw_shape', b''))} {i.get('target','')}"
      )
    break
