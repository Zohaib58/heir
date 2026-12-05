#!/usr/bin/env python3
"""Timeline-level stats for one XProf server trace (all chips + host).

Usage: extract_timeline.py <trace-dir> <out.json>
Per TPU: step (module) durations, busy time (union of top-level op intervals),
idle inside steps, gaps between steps, async copy (DMA) time, barrier waits.
Across TPUs: start/end skew per step. Host: python step annotations, dispatch
(PjitFunction), execute-prepare/semaphore/input-handling time per step.
"""
import collections, json, statistics, sys
from pathlib import Path
from jax._src.profiler import ProfileData

trace_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
pd = ProfileData.from_file(str(next(trace_dir.rglob("*.xplane.pb"))))


def union_ns(intervals):
  total, cur_s, cur_e = 0, None, None
  for s, e in sorted(intervals):
    if cur_e is None or s > cur_e:
      if cur_e is not None:
        total += cur_e - cur_s
      cur_s, cur_e = s, e
    else:
      cur_e = max(cur_e, e)
  return total + ((cur_e - cur_s) if cur_e is not None else 0)


res = {"devices": {}, "host": {}}
starts = collections.defaultdict(list)
ends = collections.defaultdict(list)
for plane in pd.planes:
  if plane.name.startswith("/device:TPU:"):
    lines = {l.name: list(l.events) for l in plane.lines}
    mods = sorted(lines.get("XLA Modules", []), key=lambda e: e.start_ns)
    ops = lines.get("XLA Ops", [])
    steps = []
    for i, m in enumerate(mods):
      inside = [
          (o.start_ns, o.end_ns)
          for o in ops
          if o.start_ns >= m.start_ns and o.end_ns <= m.end_ns
      ]
      busy = union_ns(inside)
      steps.append({
          "module": m.name,
          "dur_us": m.duration_ns / 1e3,
          "busy_us": busy / 1e3,
          "idle_in_step_us": (m.duration_ns - busy) / 1e3,
          "n_ops": len(inside),
      })
      starts[i].append(m.start_ns)
      ends[i].append(m.end_ns)
    gaps = [(b.start_ns - a.end_ns) / 1e3 for a, b in zip(mods, mods[1:])]
    asyn = lines.get("Async XLA Ops", [])
    tm = collections.Counter()
    tmc = collections.Counter()
    for e in lines.get("XLA TraceMe", []):
      tm[e.name] += e.duration_ns / 1e3
      tmc[e.name] += 1
    op_names = collections.Counter(
        o.name.split(" = ")[0].lstrip("%").rsplit(".", 1)[0] for o in ops
    )
    res["devices"][plane.name] = {
        "steps": steps,
        "gaps_between_steps_us": gaps,
        "async_ops": len(asyn),
        "async_union_us": (
            union_ns([(a.start_ns, a.end_ns) for a in asyn]) / 1e3
        ),
        "traceme_us": dict(tm),
        "traceme_count": dict(tmc),
        "op_kinds_top": op_names.most_common(15),
    }
  elif plane.name == "/host:CPU":
    h = collections.defaultdict(list)
    for line in plane.lines:
      for e in line.events:
        h[(line.name.split("/")[0], e.name)].append(e.duration_ns / 1e3)
    res["host"] = {
        f"{k[0]}|{k[1]}": {
            "n": len(v),
            "total_us": sum(v),
            "median_us": statistics.median(v),
        }
        for k, v in h.items()
    }
res["step_skew_us"] = [
    {
        "start_skew": (max(starts[i]) - min(starts[i])) / 1e3,
        "end_skew": (max(ends[i]) - min(ends[i])) / 1e3,
    }
    for i in sorted(starts)
]
out.write_text(json.dumps(res, indent=1))
d0 = next(iter(res["devices"].values()))
print(
    f"{out.name}: {len(res['devices'])} TPUs, step"
    f" {statistics.median(s['dur_us'] for s in d0['steps'])/1e3:.2f} ms, busy"
    f" {statistics.median(s['busy_us'] for s in d0['steps'])/1e3:.2f} ms"
)
