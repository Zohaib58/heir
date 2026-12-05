#!/usr/bin/env python3
"""Match the same kind of vector fusion across local batch sizes and compare per-image cost.

Fusion key = (category, number of operands, output shape with leading batch dims removed).
Usage: fusion_scaling.py <variant-dir-prefix> <model>   e.g.  vmap lenet-8k
"""
import collections, csv, gzip, re, sys

var, model = sys.argv[1], sys.argv[2]
files = {
    8: f"data/hlo_stats/c1-{var}__{model}-c1.csv.gz",
    4: f"data/hlo_stats/{var}__{model}-c2.csv.gz",
    2: f"data/hlo_stats/{var}__{model}-c4.csv.gz",
    1: f"data/hlo_stats/{var}__{model}-c8.csv.gz",
}


def key(r):
  shp = r["output_shape"]
  dims = re.findall(r"(\w+)\[([\d,]*)\]", shp)
  norm = []
  for dt, d in dims[:2]:
    ds = [int(x) for x in d.split(",") if x]
    # strip leading local-batch / size-1 dims: keep the trailing (elements?, rows, cols, limbs)
    norm.append(f"{dt}[{','.join(map(str, ds[-4:]))}]")
  nop = int(r["n_operands"] or 0)
  bucket = (
      nop
      if nop < 8
      else (8 if nop < 16 else 16 if nop < 32 else 32 if nop < 64 else 64)
  )
  return (r["HLO op category"], bucket, "+".join(norm))


data = {}
for lb, f in files.items():
  agg = collections.defaultdict(lambda: [0.0, 0, 0.0])
  with gzip.open(f, "rt") as fh:
    for r in csv.DictReader(fh):
      if r["HLO op category"] != "loop fusion":
        continue
      k = key(r)
      st = float(r["Total self time (us)"] or 0)
      a = agg[k]
      a[0] += st
      a[1] += int(float(r["#Occurrences"] or 0))
      a[2] += float(r["HBM BW (GiB/s)"] or 0) * st
  data[lb] = agg
tot8 = sum(v[0] for v in data[8].values())
keys = sorted(
    set().union(*[set(d) for d in data.values()]),
    key=lambda k: -(data[8].get(k, [0])[0] + data[1].get(k, [0])[0]),
)
print(
    f"{var} {model}: vector-fusion groups, chip-us per image (lb 8/4/2/1) | avg"
    " HBM GiB/s (lb 8 vs 1)"
)
for k in keys[:14]:
  per = [data[lb].get(k, [0, 0, 0])[0] / 40 for lb in (8, 4, 2, 1)]
  bw = [
      (data[lb][k][2] / data[lb][k][0])
      if data[lb].get(k) and data[lb][k][0]
      else 0
      for lb in (8, 1)
  ]
  occ = [data[lb].get(k, [0, 0])[1] / 40 for lb in (8, 1)]
  print(
      f"  ops={k[1]:>2} out={k[2][:44]:44s} | "
      + " / ".join(f"{x:7.0f}" for x in per)
      + f" | bw {bw[0]:6.0f} vs {bw[1]:6.0f} | calls/img {occ[0]:6.1f} vs"
      f" {occ[1]:6.1f}"
  )
