#!/usr/bin/env python3
"""Compare float64-variant HEIR logits with the earlier plaintext/native runs.

Reads the existing plaintext, native, and (float32) HEIR records from the
original paired-accuracy campaigns (LeNet 8K: October 16; the other five:
November 17) and the new HEIR records from a float64 run. With
``--previous``, also compares the new HEIR records with an earlier float64
run. Applies the same checks and metrics as
``paired_model_accuracy.aggregate`` (labels, normalized-input hashes, dataset
and weight hashes, ordering; accuracy with failures in the denominator;
agreement and logit differences over successful pairs), without modifying
any record. ``--allow-partial`` compares only the HEIR rows written so far.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MODELS = tuple(
    f'{f}-{d}k' for f in ('lenet', 'alexnet-tiny') for d in (8, 16, 32)
)
CAMPAIGNS = Path('benchmark-results/paired-model-campaigns')


def baseline_dir(root, model):
  """Directory with the original plaintext/native/float32-HEIR records."""
  if model == 'lenet-8k':
    return root / 'lenet-8k-full10000-20261016'
  return root / 'remaining-five-full10000-20261117' / model


def rows(path):
  return [json.loads(line) for line in path.read_text().splitlines()]


def compare(a, b):
  pairs = [
      (x, y) for x, y in zip(a, b) if 'error' not in x and 'error' not in y
  ]
  d = np.array([np.abs(np.array(x['logits']) - y['logits']) for x, y in pairs])
  return {
      'successful_pairs': len(pairs),
      'prediction_agreement': sum(
          x['prediction'] == y['prediction'] for x, y in pairs
      ) / len(pairs),
      'max_absolute_logit_difference': float(d.max()),
      'mean_absolute_logit_difference': float(d.mean()),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--campaigns',
      type=Path,
      default=CAMPAIGNS,
      help='root of the original paired-accuracy campaigns',
  )
  parser.add_argument(
      '--new',
      type=Path,
      required=True,
      help='directory with <model>/heir.jsonl',
  )
  parser.add_argument(
      '--previous',
      type=Path,
      help='earlier float64 run (<model>/heir.jsonl) to compare against',
  )
  parser.add_argument('--count', type=int, default=10000)
  parser.add_argument('--allow-partial', action='store_true')
  parser.add_argument('--output', type=Path)
  args = parser.parse_args()
  report = {}
  for model in MODELS:
    new_path = args.new / model / 'heir.jsonl'
    if not new_path.exists():
      continue
    base = baseline_dir(args.campaigns, model)
    old = {
        p: rows(base / (p + '.jsonl')) for p in ('plaintext', 'native', 'heir')
    }
    if args.previous:
      old['heir_f64_previous'] = rows(args.previous / model / 'heir.jsonl')
    new = rows(new_path)
    n = len(new) if args.allow_partial else args.count
    if len(new) < n or n == 0:
      raise ValueError(f'{model}: {len(new)} of {n} HEIR rows')
    records = {**{p: r[:n] for p, r in old.items()}, 'heir_f64': new[:n]}
    for p, r in records.items():
      if [x['index'] for x in r] != list(range(n)):
        raise ValueError(
            f'{model}: missing, duplicate, or unordered examples: {p}'
        )
    for i in range(n):
      if len({r[i]['label'] for r in records.values()}) != 1:
        raise ValueError(f'{model}: labels differ at {i}')
      if len({r[i].get('input_sha256') for r in records.values()}) != 1:
        raise ValueError(f'{model}: normalized inputs differ at {i}')
    meta = [
        json.loads((base / (p + '-metadata.json')).read_text())
        for p in ('plaintext', 'native')
    ]
    new_meta_path = args.new / model / 'heir-metadata.json'
    if new_meta_path.exists():
      meta.append(json.loads(new_meta_path.read_text()))
    if any(
        (m['dataset_sha256'], m['weight_sha256'])
        != (meta[0]['dataset_sha256'], meta[0]['weight_sha256'])
        for m in meta
    ):
      raise ValueError(f'{model}: dataset or loaded-weight hashes differ')
    report[model] = {
        'count': n,
        'complete': n == args.count,
        'compiled_source_sha256': (
            meta[-1].get('compiled_source_sha256')
            if new_meta_path.exists()
            else None
        ),
        'accuracy': {
            p: sum(x.get('prediction') == x['label'] for x in r) / n
            for p, r in records.items()
        },
        'failures': {
            p: sum('error' in x for x in r) for p, r in records.items()
        },
        'comparisons': {
            f'{a}-{b}': compare(records[a], records[b])
            for a, b in (
                ('plaintext', 'heir_f64'),
                ('native', 'heir_f64'),
                ('plaintext', 'native'),
                ('plaintext', 'heir'),
                ('heir', 'heir_f64'),
            )
            + ((('heir_f64_previous', 'heir_f64'),) if args.previous else ())
        },
    }
    c = report[model]['comparisons']
    print(
        f'{model:17s} n={n:5d}  plaintext-HEIR(f64) max'
        f' {c["plaintext-heir_f64"]["max_absolute_logit_difference"]:.3e} '
        ' native-HEIR(f64) max'
        f' {c["native-heir_f64"]["max_absolute_logit_difference"]:.3e} '
        ' plaintext-native max'
        f' {c["plaintext-native"]["max_absolute_logit_difference"]:.3e}  old'
        ' plaintext-HEIR max'
        f' {c["plaintext-heir"]["max_absolute_logit_difference"]:.3e} '
        ' agreement(native,HEIR f64)'
        f' {c["native-heir_f64"]["prediction_agreement"]:.4f}  failures'
        f' {report[model]["failures"]["heir_f64"]}'
        + (
            '  previous-f64 vs new max'
            f' {c["heir_f64_previous-heir_f64"]["max_absolute_logit_difference"]:.3e}'
            if args.previous
            else ''
        )
    )
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
  main()
