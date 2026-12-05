#!/usr/bin/env python3
"""Website-style online/offline phase tables from benchmark result JSONs.

Online (ms, medians, each timed on its own, not additive): pack, encode+encrypt,
raw compute, decrypt, extract, and client-to-client.
Offline (s): crypto init (= generate context + PKE keygen + eval keygen +
eval-key layout + configure context), preprocessing, preparation/compile, total.
Usage: phases.py RESULTS_DIR [GRAN_DIR]
"""
import glob, json, os, sys

res = sys.argv[1]
gran = sys.argv[2] if len(sys.argv) > 2 else None
ORDER = [
    'orig',
    'full',
    'layer',
    'ops256',
    'ops128',
    'flat128',
    'ops64',
    'ops32',
    'ops8',
    'ops1',
]
MODELS = [
    'alexnet8k',
    'alexnet16k',
    'alexnet32k',
    'lenet8k',
    'lenet16k',
    'lenet32k',
]
rows = []
for m in MODELS:
  for v in ORDER:
    f = sorted(glob.glob(f'{res}/{m}-{v}-tim*.json'))
    if f:
      rows.append((m, v, json.load(open(f[0])), os.path.basename(f[0])[:-5]))
med = lambda r, k: r[k]['median_s'] * 1e3
print(
    '### Online phase breakdown (ms, medians of 10; stages timed independently,'
    ' not additive)\n'
)
print(
    '| Model | Split | Pack | Encode+Encrypt | Raw compute | Decrypt | Extract'
    ' | Client-to-client |'
)
print('|---|---|--:|--:|--:|--:|--:|--:|')
for m, v, r, _ in rows:
  print(
      f"| {m} | {v} | {med(r,'pack_input'):.3f} |"
      f" {med(r,'encode_encrypt'):.2f} | {med(r,'raw_executable'):.2f} |"
      f" {med(r,'decrypt_slots'):.2f} | {med(r,'output_extract'):.3f} |"
      f" {med(r,'raw_client_to_client'):.1f} |"
  )
print('\n### Offline phase breakdown (s, one sample each)\n')
print(
    '| Model | Split | Gen ctx (ms) | PKE keygen | Eval keygen | Eval-key'
    ' layout | Configure ctx | Crypto init | Preprocessing | Prep/compile | of'
    ' which XLA lower+compile | Setup total |'
)
print('|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|')
for m, v, r, tag in rows:
  st = r['setup_timings_ms']
  ci = sum(st.values()) / 1e3
  xla = '-'
  if gran and os.path.exists(f'{gran}/{tag}.json'):
    g = json.load(open(f'{gran}/{tag}.json'))
    xla = f"{g['total_lower_s'] + g['total_compile_s']:.0f}"
  print(
      f"| {m} | {v} | {st['generate_crypto_context']:.3f} |"
      f" {st['keygen_pke']/1e3:.2f} | {st['keygen_eval']/1e3:.2f} |"
      f" {st['eval_key_layout']/1e3:.2f} |"
      f" {st['configure_crypto_context']/1e3:.2f} | {ci:.1f} |"
      f" {r['preprocessing_s']:.1f} | {r['preparation_compile_s']:.0f} |"
      f" {xla} | {r['setup_total_s']:.0f} |"
  )
