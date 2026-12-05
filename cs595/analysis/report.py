#!/usr/bin/env python3
"""Build report.html (tables + heatmap) and report_tables.md from matrix.json."""
import collections, html, json, os

M = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{M}/matrix.json"))
I = {(r["model"], r["ring"], r["gb"], r["variant"], r["compile"]): r for r in R}
MODELS = [("alexnet-tiny", "AlexNet-Tiny"), ("lenet", "LeNet")]
RINGS = [8192, 16384, 32768]
K = lambda n: f"{n // 1024}K"
DRIVE = {
    "matrix": "https://drive.google.com/drive/folders/16JHbJwIGDRl-Vh15RPhSNIWOoffNdHIH",
    "alex16k_gb8": "https://drive.google.com/drive/folders/1S-cwItXIrIFE49KnDu_50AFa4gFvWqgs",
    "lenet8k": "https://drive.google.com/drive/folders/16622UlO6cV2GZYdb5QZUVE84UT74RFId",
}


def mix(a, b, t):
  a = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
  b = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
  return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def heat(v, cap=8.0):
  t = min(abs(v) / cap, 1.0)
  bg = mix("#efefef", "#257de0" if v < 0 else "#ec4647", t)
  ink = "#ffffff" if t > 0.6 else "#1a1a1a"
  return bg, ink


def f(x, d=2):
  return f"{x:.{d}f}"


def pct(x):
  return f"{x:+.2f}%"


def gib(b):
  return f"{b / 2**30:.2f}"


def hist(h):
  return " ".join(
      f"{k}&times;{v}" if False else f"{k}:{v}"
      for k, v in sorted(h.items(), key=lambda kv: int(kv[0]))
  )


def row(m, ring, gb, v):
  return I[(m, ring, gb, v, 1)]


# ---------------- performance table ----------------
perf = [
    "<table><thead><tr><th>Model</th><th>Ring</th><th>Batch</th><th>Variant</th><th>Server"
    " ms/batch</th><th>Server ms/img</th><th>&Delta; server</th><th>Device"
    " ms/batch</th><th>Device ms/img</th><th>&Delta; device</th><th>Orig."
    " compile spread (device)</th><th>Batched compile"
    " s</th><th>Correctness</th></tr></thead><tbody>"
]
for m, mn in MODELS:
  for ring in RINGS:
    for gb in (1, 8):
      for v in ("original", "cap16", "cap8"):
        r = row(m, ring, gb, v)
        sp = r.get("device_ms_batch_orig_spread_pct")
        corr = (
            f'{r["status"]} ({r["bitwise_vs_own_single"]} bitwise vs own single'
            f' plan; {r["logits_ok"]} logits)'
        )
        perf.append(
            f"<tr class='{v}'><td>{mn}</td><td>{K(ring)}</td><td>{gb}</td><td>{v}</td>"
            f"<td>{f(r['server_ms_batch'])}</td><td>{f(r['server_ms_img'])}</td>"
            f"<td>{'' if v == 'original' else pct(r['server_ms_batch_delta_pct'])}</td>"
            f"<td>{f(r['device_ms_batch'])}</td><td>{f(r['device_ms_img'])}</td>"
            f"<td>{'' if v == 'original' else pct(r['device_ms_batch_delta_pct'])}</td>"
            f"<td>{'' if v != 'original' else (f(sp, 3) + '%' if sp is not None else 'n/a')}</td>"
            f"<td>{r['batched_compile_s']:.0f}</td><td>{corr}</td></tr>"
        )
perf.append("</tbody></table>")

# ---------------- heatmap ----------------
hm = [
    "<table class='heat'><thead><tr><th rowspan=2>Model</th><th"
    " rowspan=2>Ring</th>"
    "<th colspan=2>Batch 1</th><th colspan=2>Batch 8</th></tr>"
    "<tr><th>Cap16</th><th>Cap8</th><th>Cap16</th><th>Cap8</th></tr></thead><tbody>"
]
for m, mn in MODELS:
  for ring in RINGS:
    cells = []
    for gb in (1, 8):
      for v in ("cap16", "cap8"):
        r = row(m, ring, gb, v)
        d, s = r["device_ms_batch_delta_pct"], r["server_ms_batch_delta_pct"]
        bg, ink = heat(d)
        cells.append(
            f"<td class='hc' style='background:{bg};color:{ink}'"
            f" title='{mn} {K(ring)} batch {gb} {v}: device {d:+.2f}%, server"
            f" {s:+.2f}%'><b>{d:+.1f}%</b><br><small>server"
            f" {s:+.1f}%</small></td>"
        )
    hm.append(f"<tr><th>{mn}</th><th>{K(ring)}</th>{''.join(cells)}</tr>")
hm.append("</tbody></table>")
legend = (
    "<div class='legend'><span style='background:#257de0'></span> faster"
    " &nbsp;<span style='background:#efefef'></span> no change &nbsp;<span"
    " style='background:#ec4647'></span> slower &nbsp; (colour saturates at"
    " &plusmn;8%; every cell also prints its value)</div>"
)

# ---------------- HLO structure table ----------------
hs = [
    "<table><thead><tr><th>Model</th><th>Ring</th><th>Batch</th><th>Variant</th><th>MAC"
    " fusions</th><th>MAC width histogram (products:fusions)</th><th>Max"
    " width</th><th>Max operands</th><th>Operand-count range</th><th>Products"
    " in MACs / unique / HEIR</th><th>Recomputed products</th><th>Combine"
    " kernels</th><th>Partial-sum buffers</th><th>Kernels"
    " total</th></tr></thead><tbody>"
]
for m, mn in MODELS:
  for ring in RINGS:
    for gb in (1, 8):
      for v in ("original", "cap16", "cap8"):
        r = row(m, ring, gb, v)
        ops = sorted(int(k) for k in r["mac_operands_hist"])
        hs.append(
            f"<tr class='{v}'><td>{mn}</td><td>{K(ring)}</td><td>{gb}</td><td>{v}</td>"
            f"<td>{r['mac_fusions']}</td><td"
            f" class='mono'>{hist(r['mac_width_hist'])}</td>"
            f"<td>{r['mac_width_max']}</td><td>{r['mac_operands_max']}</td><td>{ops[0]}&ndash;{ops[-1]}</td>"
            f"<td>{r['mac_terms_total']} / {r['mac_products_unique']} /"
            f" {r['heir_products']}</td>"
            f"<td>{r['mac_terms_recomputed']}</td><td>{r['combine_kernels']}</td>"
            f"<td>{r['partial_sum_buffers']} ({r['partial_sum_bytes'] / 2**20:.0f} MiB)</td>"
            f"<td>{r['kernels_total']}</td></tr>"
        )
hs.append("</tbody></table>")

# ---------------- memory table ----------------
ms = [
    "<table><thead><tr><th>Model</th><th>Ring</th><th>Batch</th><th>Variant</th><th>MAC"
    " inputs in HBM (GiB, assigned)</th><th>MAC inputs in VMEM (GiB,"
    " assigned)</th><th>HBM share</th><th>XProf HBM, MAC kernels"
    " (GiB/step)</th><th>XProf coverage of MAC time</th><th>MAC outputs by"
    " space (MiB)</th><th>Prefetches (count / GiB)</th><th>Re-prefetch"
    " copies</th><th>MAC ms (meas + rec)</th><th>non-MAC ms (meas +"
    " rec)</th><th>Recovered share of step</th></tr></thead><tbody>"
]
for m, mn in MODELS:
  for ring in RINGS:
    for gb in (1, 8):
      for v in ("original", "cap16", "cap8"):
        r = row(m, ring, gb, v)
        mo = ", ".join(
            f"{k} {b / 2**20:.0f}"
            for k, b in sorted(r["mac_output_bytes_by_space"].items())
        )
        rec = (
            (r["mac_rec_ms"] + r["nonmac_rec_ms"]) / r["device_ms_batch"] * 100
        )
        ms.append(
            f"<tr class='{v}'><td>{mn}</td><td>{K(ring)}</td><td>{gb}</td><td>{v}</td><td>{gib(r['mac_in_hbm_bytes'])}</td><td>{gib(r['mac_in_vmem_bytes'])}</td><td>{r['mac_in_hbm_share'] * 100:.1f}%</td><td>{f(r['mac_xprof_hbm_gib'])}</td><td>{r['mac_xprof_coverage'] * 100:.0f}%</td><td>{mo}</td><td>{r['prefetch_count']} /"
            f" {r['prefetch_bytes'] / 2**30:.2f}</td><td>{r['prefetch_extra_copies']}</td><td>{f(r['mac_meas_ms'])} +"
            f" {f(r['mac_rec_ms'])}</td><td>{f(r['nonmac_meas_ms'])} +"
            f" {f(r['nonmac_rec_ms'])}</td><td>{rec:.1f}%</td></tr>"
        )
ms.append("</tbody></table>")

# ---------------- per-layer delta table ----------------
ly = [
    "<table><thead><tr><th>Model</th><th>Ring</th><th>Batch</th><th>Variant</th><th>&Delta;"
    " step (ms)</th><th>&Delta; L1 MAC ms</th><th>&Delta; L2 MAC"
    " ms</th><th>&Delta; L3 MAC ms</th><th>&Delta; non-MAC ms</th><th>&Delta;"
    " L1 assigned HBM (GiB)</th><th>&Delta; L1 XProf HBM (GiB)</th><th>&Delta;"
    " L2 assigned HBM (GiB)</th><th>&Delta; L2 XProf HBM"
    " (GiB)</th></tr></thead><tbody>"
]
for m, mn in MODELS:
  for ring in RINGS:
    for gb in (1, 8):
      o = row(m, ring, gb, "original")
      for v in ("cap16", "cap8"):
        r = row(m, ring, gb, v)
        d = lambda k: r.get(k, 0) - o.get(k, 0)
        nm = (r["nonmac_meas_ms"] + r["nonmac_rec_ms"]) - (
            o["nonmac_meas_ms"] + o["nonmac_rec_ms"]
        )
        ly.append(
            f"<tr><td>{mn}</td><td>{K(ring)}</td><td>{gb}</td><td>{v}</td>"
            f"<td>{d('device_ms_batch'):+.2f}</td><td>{d('L1_mac_ms'):+.2f}</td><td>{d('L2_mac_ms'):+.2f}</td>"
            f"<td>{d('L3_mac_ms'):+.2f}</td><td>{nm:+.2f}</td>"
            f"<td>{d('L1_mac_in_hbm_bytes') / 2**30:+.2f}</td><td>{d('L1_mac_xprof_hbm_gib'):+.2f}</td>"
            f"<td>{d('L2_mac_in_hbm_bytes') / 2**30:+.2f}</td><td>{d('L2_mac_xprof_hbm_gib'):+.2f}</td></tr>"
        )
ly.append("</tbody></table>")

body = open(f"{M}/report_body.html").read()
for key, val in {
    "PERF": "".join(perf),
    "HEAT": "".join(hm) + legend,
    "HLO": "".join(hs),
    "MEM": "".join(ms),
    "LAYER": "".join(ly),
    **{f"DRIVE_{k}": v for k, v in DRIVE.items()},
}.items():
  body = body.replace("{{" + key + "}}", val)
css = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1400px;margin:2rem auto;padding:0 1.5rem;color:#1a1a1a;line-height:1.5}
h1{font-size:1.6rem}h2{margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}h3{margin-top:1.5rem}
table{border-collapse:collapse;font-size:.78rem;margin:.8rem 0;display:block;overflow-x:auto}
th,td{border:1px solid #e3e3e3;padding:.25rem .45rem;text-align:right;white-space:nowrap}
th{background:#f6f6f6;text-align:center}td:nth-child(-n+4){text-align:left}
tr.original td{background:#fafafa}.mono{font-family:ui-monospace,monospace;text-align:left}
table.heat td.hc{text-align:center;min-width:6.5rem;padding:.5rem;border:2px solid #fff}
.legend span{display:inline-block;width:1rem;height:.8rem;vertical-align:middle;border:1px solid #ccc}
.tag{font-size:.7rem;font-weight:600;padding:.05rem .35rem;border-radius:.25rem;margin-right:.3rem}
.m{background:#dbeafe;color:#1e3a8a}.c{background:#ede9fe;color:#4c1d95}.h{background:#fef3c7;color:#78350f}
.box{background:#f8f8f8;border-left:3px solid #999;padding:.6rem 1rem;margin:1rem 0}
@media (prefers-color-scheme: dark){:root:not([data-theme=light]) body{background:#191919;color:#e6e6e6}th{background:#262626}th,td{border-color:#333}
tr.original td{background:#1f1f1f}.box{background:#222}}
:root[data-theme=dark] body{background:#191919;color:#e6e6e6}:root[data-theme=dark] th{background:#262626}:root[data-theme=dark] tr.original td{background:#1f1f1f}:root[data-theme=dark] .box{background:#222}
*{box-sizing:border-box}a{color:#257de0}
"""
out = (
    "<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport'"
    " content='width=device-width,initial-scale=1'><title>MAC fusion"
    " restriction: full"
    f" matrix</title><style>{css}</style></head><body>{body}</body></html>"
)
open(f"{M}/report.html", "w").write(out)
print("wrote report.html", len(out))
