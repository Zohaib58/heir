#!/usr/bin/env python3
"""Closure check: does missing-trace-event time explain the 'idle'?
Every HLO op in the unrolled vmap program runs once per step per chip, so its expected
#Occurrences = mode over ops. Ops below the mode lost events; their missing time is
(expected - seen) x avg self time. Compare with idle = steps*chips*step_ms - total self time.
Ops never seen at all can't be estimated here (they are 0 rows) -> reported separately as residual.
"""
import csv, glob, gzip, json, collections, os, sys

base = os.environ.get("XPROF_DATA_DIR", "data")  # extracted XProf tool data
summ = {
    (r["variant"], r["model"], int(r["chips"])): r
    for r in csv.DictReader(open(f"{base}/timeline_summary.csv"))
}
print(
    f"{'config':34s} {'lb':>2s} {'idle_ms/step':>12s} {'dropped_est':>11s} {'explained':>9s} {'ops_short':>9s} {'mode':>4s}"
)
out = []
for f in sorted(glob.glob(f"{base}/hlo_stats/*vmap__*.csv.gz")):
  v, rest = f.split("/")[-1][:-7].split("__")
  model, c = rest.rsplit("-c", 1)
  c = int(c)
  s = summ[("vmap", model, c)]
  R = list(csv.DictReader(gzip.open(f, "rt")))
  occ = collections.Counter(
      int(float(r["#Occurrences"]))
      for r in R
      if r["HLO op category"] not in ("custom-call",)
  )
  mode = occ.most_common(1)[0][0]
  short = [r for r in R if 0 < float(r["#Occurrences"]) < mode]
  dropped = (
      sum(
          (mode - float(r["#Occurrences"])) * float(r["Avg. self time (us)"])
          for r in short
      )
      / 1e3
  )  # ms, over all chips/steps
  instances = mode  # = steps x chips
  dropped_per_step = dropped / instances
  step_ms = float(s["device_ms_per_call"])
  idle_step = step_ms * (1 - float(s["busy_pct"]) / 100)
  tot_self = sum(float(r["Total self time (us)"]) for r in R) / 1e3 / instances
  gap_by_self = step_ms - tot_self
  out.append({
      "config": f"{v}/{model}-c{c}",
      "local_batch": int(s["local_batch"]),
      "step_ms": step_ms,
      "idle_ms_per_step": idle_step,
      "step_minus_self_ms": gap_by_self,
      "dropped_event_ms_per_step": dropped_per_step,
      "ops_with_dropped_events": len(short),
      "expected_occurrences": mode,
  })
  print(
      f"{v+'/'+model+'-c'+str(c):34s} {s['local_batch']:>2s} {idle_step:12.2f} {dropped_per_step:11.2f} {100*dropped_per_step/max(idle_step,1e-9):8.1f}%"
      f" {len(short):9d} {mode:4d}   (step-self {gap_by_self:.2f})"
  )
json.dump(out, open(f"{base}/dropped_events.json", "w"), indent=1)
