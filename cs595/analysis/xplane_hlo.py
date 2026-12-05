#!/usr/bin/env python3
"""Minimal protobuf reader: pull the optimized HloProto(s) out of an .xplane.pb.

XSpace.planes(1) -> XPlane{name(2), event_metadata(4): map<int64, XEventMetadata{name(2), metadata(3), stats(5): XStat{bytes_value(6)}}>}.
On the "/host:metadata" plane each XEventMetadata.metadata is a serialized xla.HloProto.
HloProto.hlo_module(1) -> HloModuleProto{name(1), computations(3)} ->
HloComputationProto{name(1), instructions(2)} -> HloInstructionProto{name(1), opcode(2), shape(3),
operand_ids(36), called_computation_ids(38), id(35)} ; ShapeProto{element_type(2), dimensions(3)}.

Usage: xplane_hlo.py <xplane.pb> <fused-computation-name-or-fusion-op-name>...
Prints an opcode/dtype histogram of each requested fused computation.
"""
import collections, sys


def varint(b, i):
  r = s = 0
  while True:
    c = b[i]
    i += 1
    r |= (c & 0x7F) << s
    s += 7
    if c < 0x80:
      return r, i


def fields(b):
  i, n = 0, len(b)
  while i < n:
    k, i = varint(b, i)
    f, t = k >> 3, k & 7
    if t == 0:
      v, i = varint(b, i)
    elif t == 1:
      v = b[i : i + 8]
      i += 8
    elif t == 2:
      l, i = varint(b, i)
      v = b[i : i + l]
      i += l
    elif t == 5:
      v = b[i : i + 4]
      i += 4
    else:
      raise ValueError(f"wire type {t}")
    yield f, t, v


def packed_ints(v):
  out, i = [], 0
  while i < len(v):
    x, i = varint(v, i)
    out.append(x)
  return out


PRIM = {
    1: "pred",
    2: "s8",
    3: "s16",
    4: "s32",
    5: "s64",
    6: "u8",
    7: "u16",
    8: "u32",
    9: "u64",
    10: "f16",
    11: "f32",
    12: "f64",
    13: "tuple",
    16: "bf16",
}


def shape(v):
  et, dims = None, []
  for f, t, x in fields(v):
    if f == 2:
      et = PRIM.get(x, str(x))
    elif f == 3:
      dims += packed_ints(x) if t == 2 else [x]
  return et, dims


def hlo_modules(path):
  data = open(path, "rb").read()
  for f, t, plane in fields(data):
    if f != 1:
      continue
    name = next((x.decode() for ff, tt, x in fields(plane) if ff == 2), "")
    if name != "/host:metadata":
      continue
    for ff, tt, entry in fields(plane):
      if ff != 4:
        continue
      for f2, t2, md in fields(entry):  # map entry: key(1), value(2)
        if f2 != 2:
          continue
        for f3, t3, v in fields(md):
          if f3 == 3 and v:
            yield v  # XEventMetadata.metadata
          elif f3 == 5:  # XEventMetadata.stats -> XStat.bytes_value(6)
            for f4, t4, w in fields(v):
              if f4 == 6 and len(w) > 1000:
                yield w


def computations(hlo_proto):
  for f, t, mod in fields(hlo_proto):
    if f != 1:
      continue
    for f2, t2, comp in fields(mod):
      if f2 != 3:
        continue
      cname, instrs = "", []
      for f3, t3, x in fields(comp):
        if f3 == 1:
          cname = x.decode()
        elif f3 == 2:
          ins = {"name": "", "op": "", "shape": (None, [])}
          for f4, t4, y in fields(x):
            if f4 == 1:
              ins["name"] = y.decode()
            elif f4 == 2:
              ins["op"] = y.decode()
            elif f4 == 3:
              ins["shape"] = shape(y)
          instrs.append(ins)
      yield cname, instrs


if __name__ == "__main__":
  path, wanted = sys.argv[1], set(sys.argv[2:])
  found = 0
  for blob in hlo_modules(path):
    comps = dict(computations(blob))
    print(
        f"HLO module: {len(comps)} computations,"
        f" {sum(len(v) for v in comps.values())} instructions"
    )
    fusion_calls = {}
    for cname, instrs in comps.items():
      for ins in instrs:
        if ins["name"] in wanted:
          fusion_calls[ins["name"]] = ins
    for w in sorted(wanted):
      target = w if w in comps else None
      if not target:
        continue
      instrs = comps[target]
      found += 1
      ops = collections.Counter(i["op"] for i in instrs)
      dt = collections.Counter(
          (i["op"], i["shape"][0])
          for i in instrs
          if i["op"]
          in (
              "multiply",
              "add",
              "subtract",
              "compare",
              "select",
              "convert",
              "shift-right-logical",
              "and",
              "broadcast",
          )
      )
      big = collections.Counter(len(i["shape"][1]) for i in instrs)
      print(
          f"\n== {target}: {len(instrs)} instructions; opcodes"
          f" {ops.most_common(14)}"
      )
      print(
          "   arithmetic by dtype:"
          f" {sorted(dt.items(), key=lambda kv: -kv[1])[:14]}"
      )
      print(f"   rank histogram: {dict(big)}; root shape {instrs[-1]['shape']}")
  print("found", found)
