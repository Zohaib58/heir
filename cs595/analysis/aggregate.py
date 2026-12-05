#!/usr/bin/env python3
"""Consolidate the fusion-restriction matrix: results/*.json (benchmark) + kernels/*.json (trace/HLO).

Writes matrix.json and matrix.csv (one row per run, r2 = independent recompile of the Original)
and prints the tables. Provenance per field:
  measured  = benchmark wall-clock (server/execute/e2e, compile) or recorded trace events
  recovered = idle trace gaps re-assigned to unrecorded kernels (estimate)
  compiler  = read from the compiled HLO (structure, memory-space assignment, prefetch copies)
  xprof     = XProf hlo_stats accounting (HBM BW x self time; recorded ops only; not a HW counter)
"""
import collections, csv, glob, json, os, statistics, sys

M = os.path.dirname(os.path.abspath(__file__))
SEC = {8192: ("FAIL", 218), 16384: ("FAIL", 438), 32768: ("PASS", 881)}
RING = {"8k": 8192, "16k": 16384, "32k": 32768}


def parse(run):
  r2 = run.endswith("-r2")
  base = run[:-3] if r2 else run
  model, rest = base.rsplit("-", 2)[0], base.rsplit("-", 2)[1:]
  tag, gb = rest[0], int(rest[1][2:])
  net, ring = model.rsplit("-", 1)
  return dict(
      run=run,
      model=net,
      ring=RING[ring],
      variant={"vmap": "original"}.get(tag, tag),
      gb=gb,
      compile=2 if r2 else 1,
  )


def hist(xs):
  return dict(sorted(collections.Counter(xs).items()))


rows = []
for rp in sorted(glob.glob(f"{M}/results/*.json")):
  run = os.path.basename(rp)[:-5]
  row = parse(run)
  b = json.load(open(rp))
  sv, ex, e2e = (
      b["timings"]["server"],
      b["timings"]["execute"],
      b["timings"]["end_to_end"],
  )
  gb = row["gb"]
  row.update(
      status=b["status"],
      bitwise_vs_own_single=f'{b["correctness"]["bitwise_equal"]}/{gb}',
      logits_ok=f'{b["correctness"]["logits_ok"]}/{gb}',
      max_abs_err=b["correctness"]["max_abs_error"],
      server_ms_batch=sv["median_s"] * 1e3,
      server_ms_img=sv["median_s"] * 1e3 / gb,
      server_min_ms=sv["min_s"] * 1e3,
      server_max_ms=sv["max_s"] * 1e3,
      execute_ms_batch=ex["median_s"] * 1e3,
      e2e_ms_batch=e2e["median_s"] * 1e3,
      setup_s=b["setup_s"],
      single_prepare_compile_s=b["single_device_prepare_s"],
      batched_compile_s=b["multichip_compile_s"],
      security_128=SEC[row["ring"]][0],
      log2QP=665.0,
      he_std_max_log2QP=SEC[row["ring"]][1],
  )
  kp = f"{M}/kernels/{run}.json"
  if os.path.exists(kp):
    k = json.load(open(kp))
    K = k["kernels"]
    mac = [x for x in K if x["family"] == "mac"]
    comb = [x for x in K if x["family"] == "mac_combine"]
    nonmac = [x for x in K if x["family"] != "mac"]
    pts = [p for x in mac for p in x["mac"]["pts"]]
    cnt = collections.Counter(pts)
    H = sum(x["in_bytes"].get("HBM", 0) for x in mac)
    V = sum(x["in_bytes"].get("VMEM", 0) for x in mac)
    cls = collections.defaultdict(collections.Counter)
    for x in mac:
      for c, d in x["in_by_class"].items():
        for sp, by in d.items():
          cls[c][sp] += by
    cov = sum(x["meas_ms"] for x in mac if x["hbm_gib"] is not None)
    mm = sum(x["meas_ms"] for x in mac)
    ps = k["partial_sums"]
    mo = k["mac_outputs"]
    pf = k["prefetches"]
    mo_sp = collections.Counter()
    for o in mo:
      mo_sp["+".join(o["space"])] += o["bytes"]
    heir = k["heir"]
    row.update(
        device_ms_batch=k["step_ms"],
        device_ms_img=k["step_ms"] / gb,
        device_steps_ms=k["steps_ms"],
        kernels_total=len(K),
        mac_fusions=len(mac),
        mac_width_hist=hist(x["mac"]["terms"] for x in mac),
        mac_operands_hist=hist(x["n_operands"] for x in mac),
        mac_width_max=max((x["mac"]["terms"] for x in mac), default=0),
        mac_operands_max=max((x["n_operands"] for x in mac), default=0),
        mac_terms_total=len(pts),
        mac_products_unique=len(cnt),
        mac_products_duplicated=sum(1 for v in cnt.values() if v > 1),
        mac_terms_recomputed=sum(v - 1 for v in cnt.values()),
        heir_products=heir["products"],
        heir_tree_widths=hist(heir["tree_widths"]),
        heir_roots_multi_use=heir["roots_multi_use"],
        heir_max_ct_sharing=heir["max_ct_sharing"],
        heir_ct_sharing_hist=heir["ct_sharing_hist"],
        mac_layer_violations=k["mac_layer_violations"],
        combine_kernels=len(comb),
        partial_sum_buffers=len(ps),
        partial_sum_bytes=sum(p["bytes"] for p in ps),
        partial_sum_space=hist(p["space"] for p in ps),
        mac_output_bytes_by_space=dict(mo_sp),
        mac_in_hbm_bytes=H,
        mac_in_vmem_bytes=V,
        mac_in_hbm_share=H / (H + V) if H + V else None,
        mac_in_by_class={c: dict(v) for c, v in cls.items()},
        mac_xprof_hbm_gib=sum(x["hbm_gib"] or 0 for x in mac),
        mac_xprof_coverage=cov / mm if mm else None,
        nonmac_xprof_hbm_gib=sum(x["hbm_gib"] or 0 for x in nonmac),
        prefetch_count=len(pf),
        prefetch_bytes=sum(p["bytes"] for p in pf),
        prefetch_by_kind={
            kk: [
                sum(1 for p in pf if p["kind"].split(":")[0] == kk),
                sum(p["bytes"] for p in pf if p["kind"].split(":")[0] == kk),
            ]
            for kk in sorted({p["kind"].split(":")[0] for p in pf})
        },
        prefetch_extra_copies=k["prefetch_reloads"]["extra_copies"],
        mac_meas_ms=mm,
        mac_rec_ms=sum(x["rec_ms"] for x in mac),
        combine_meas_ms=sum(x["meas_ms"] for x in comb),
        combine_rec_ms=sum(x["rec_ms"] for x in comb),
        nonmac_meas_ms=sum(x["meas_ms"] for x in nonmac),
        nonmac_rec_ms=sum(x["rec_ms"] for x in nonmac),
    )
    for lay in sorted({x["mac"]["layer"] for x in mac if x["mac"]["layer"]}):
      ml = [x for x in mac if x["mac"]["layer"] == lay]
      row[f"L{lay}_mac_ms"] = sum(x["meas_ms"] + x["rec_ms"] for x in ml)
      row[f"L{lay}_mac_fusions"] = len(ml)
      row[f"L{lay}_mac_xprof_hbm_gib"] = sum(x["hbm_gib"] or 0 for x in ml)
      row[f"L{lay}_mac_in_hbm_bytes"] = sum(
          x["in_bytes"].get("HBM", 0) for x in ml
      )
  rows.append(row)

# deltas vs the mean of the Original's compiles at the same model/ring/gb
orig = collections.defaultdict(list)
for r in rows:
  if r["variant"] == "original":
    orig[(r["model"], r["ring"], r["gb"])].append(r)
for r in rows:
  o = orig.get((r["model"], r["ring"], r["gb"]), [])
  for key in ("server_ms_batch", "device_ms_batch"):
    vals = [x[key] for x in o if key in x]
    if vals and key in r:
      base = statistics.mean(vals)
      r[f"{key}_orig_mean"] = base
      r[f"{key}_orig_spread_pct"] = (
          (max(vals) - min(vals)) / base * 100 if len(vals) > 1 else None
      )
      r[f"{key}_delta_pct"] = (r[key] - base) / base * 100

json.dump(rows, open(f"{M}/matrix.json", "w"), indent=1, default=str)
cols = sorted(
    {c for r in rows for c in r},
    key=lambda c: (list(rows[0]).index(c) if c in rows[0] else 999, c),
)
with open(f"{M}/matrix.csv", "w", newline="") as f:
  w = csv.DictWriter(f, fieldnames=cols)
  w.writeheader()
  for r in rows:
    w.writerow({
        c: json.dumps(v) if isinstance(v, (dict, list)) else v
        for c, v in r.items()
    })
print(f"{len(rows)} rows -> matrix.json / matrix.csv")
