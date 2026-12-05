#!/usr/bin/env python3
"""Paired MNIST/CIFAR-10 test comparison; prepare each encrypted model once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time


def read_dataset(directory, count):
  import numpy as np

  image_path = directory / 't10k-images-idx3-ubyte'
  label_path = directory / 't10k-labels-idx1-ubyte'
  images, labels = image_path.read_bytes(), label_path.read_bytes()
  magic, size, height, width = struct.unpack('>IIII', images[:16])
  label_magic, label_size = struct.unpack('>II', labels[:8])
  if (magic, label_magic, height, width) != (2051, 2049, 28, 28):
    raise ValueError('invalid MNIST IDX headers')
  if (
      size != label_size
      or len(images) != 16 + size * 784
      or len(labels) != 8 + size
  ):
    raise ValueError('MNIST image/label counts or payload sizes differ')
  if not 0 < count <= size:
    raise ValueError('count must be within the test set')
  x = np.frombuffer(images, dtype=np.uint8, offset=16).reshape(size, 28, 28)[
      :count
  ]
  y = np.frombuffer(labels, dtype=np.uint8, offset=8)[:count]
  if np.any(y > 9):
    raise ValueError('invalid class label')
  return (
      x,
      y,
      {
          p.name: hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (image_path, label_path)
      },
  )


def read_cifar10(directory, count):
  """Read only the official, checksum-verified CIFAR-10 Python test batch."""
  import pickle
  import numpy as np

  path = directory / 'test_batch'
  payload = path.read_bytes()
  if hashlib.md5(payload).hexdigest() != '40351d587109b95175f43aff81a1287e':
    raise ValueError('CIFAR-10 test_batch does not match the official checksum')
  data = pickle.loads(payload, encoding='bytes')
  images = np.asarray(data[b'data'])
  labels = np.asarray(data[b'labels'], dtype=np.int64)
  if (
      images.shape != (10000, 3072)
      or images.dtype != np.uint8
      or labels.shape != (10000,)
  ):
    raise ValueError('invalid CIFAR-10 test batch dimensions')
  if not 0 < count <= 10000 or np.any((labels < 0) | (labels > 9)):
    raise ValueError('invalid count or CIFAR-10 labels')
  return (
      images[:count].reshape(count, 3, 32, 32),
      labels[:count],
      {path.name: hashlib.sha256(payload).hexdigest()},
  )


def prepare_cifar_inputs(images):
  # Match ToTensor -> Normalize -> forward's client-side avg_pool2d.
  import numpy as np
  import torch
  from torch.nn import functional as F

  values = torch.from_numpy(images.astype(np.float32)) / 255.0
  means = torch.tensor((0.4914, 0.4822, 0.4465), dtype=torch.float32).reshape(
      1, 3, 1, 1
  )
  stds = torch.tensor((0.2023, 0.1994, 0.2010), dtype=torch.float32).reshape(
      1, 3, 1, 1
  )
  return F.avg_pool2d((values - means) / stds, 2, 2).numpy()


def aggregate(directory, count):
  import numpy as np

  paths = ('plaintext', 'native', 'heir')
  records = {
      p: [
          json.loads(line)
          for line in (directory / (p + '.jsonl')).read_text().splitlines()
      ]
      for p in paths
  }
  for p, rows in records.items():
    if len(rows) != count or [r['index'] for r in rows] != list(range(count)):
      raise ValueError('missing, duplicate, or unordered examples: ' + p)
  metadata = [
      json.loads((directory / (p + '-metadata.json')).read_text())
      for p in paths
  ]
  if any(
      (m['dataset_sha256'], m['weight_sha256'])
      != (metadata[0]['dataset_sha256'], metadata[0]['weight_sha256'])
      for m in metadata
  ):
    raise ValueError('dataset or loaded-weight hashes differ')
  if any(m['count'] != count for m in metadata):
    raise ValueError('metadata example counts differ')
  if len({(m['model'], m['dataset']) for m in metadata}) != 1:
    raise ValueError('model or dataset differs')
  full_dataset = all(m.get('dataset_count') == count for m in metadata)
  dataset = metadata[0]['dataset']
  report = {
      'count': count,
      'model': metadata[0]['model'],
      'scope': (
          f'full {dataset} test set'
          if full_dataset
          else f'fixed-order {dataset} test subset'
      ),
      'accuracy': {},
      'comparisons': {},
      'failures': {},
      'examples': [],
  }
  for p in paths:
    rows = records[p]
    report['accuracy'][p] = (
        sum(r.get('prediction') == r['label'] for r in rows) / count
    )
    report['failures'][p] = sum('error' in r for r in rows)
  for index in range(count):
    rows = {p: records[p][index] for p in paths}
    if len({r['label'] for r in rows.values()}) != 1:
      raise ValueError('labels differ')
    if len({r.get('input_sha256') for r in rows.values()}) != 1:
      raise ValueError('normalized inputs differ')
    report['examples'].append(rows)
  for a, b in (
      ('native', 'heir'),
      ('plaintext', 'native'),
      ('plaintext', 'heir'),
  ):
    pairs = [
        (x, y)
        for x, y in zip(records[a], records[b])
        if 'error' not in x and 'error' not in y
    ]
    differences = np.array(
        [np.abs(np.array(x['logits']) - y['logits']) for x, y in pairs]
    )
    report['comparisons'][a + '-' + b] = {
        'successful_pairs': len(pairs),
        'prediction_agreement': (
            sum(x['prediction'] == y['prediction'] for x, y in pairs)
            / len(pairs)
            if pairs
            else None
        ),
        'max_absolute_logit_difference': (
            float(differences.max()) if pairs else None
        ),
        'mean_absolute_logit_difference': (
            float(differences.mean()) if pairs else None
        ),
    }
  (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
  (directory / 'metrics.json').write_text(
      json.dumps({k: v for k, v in report.items() if k != 'examples'}, indent=2)
      + '\n'
  )
  import csv

  with (directory / 'predictions.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow([
        'index',
        'label',
        *[p + '_prediction' for p in paths],
        *[p + '_error' for p in paths],
    ])
    for rows in report['examples']:
      writer.writerow([
          rows['plaintext']['index'],
          rows['plaintext']['label'],
          *[rows[p].get('prediction') for p in paths],
          *[rows[p].get('error', '') for p in paths],
      ])
  return int(any(report['failures'].values()))


def validated_logits(values):
  import numpy as np

  logits = np.asarray(values, dtype=np.float64).reshape(-1)
  if logits.shape != (10,) or not np.isfinite(logits).all():
    raise ValueError('invalid logits: ' + str(logits))
  return logits


def run_batched(args, inputs, labels, infer_batch, global_batch):
  """Like the per-example loop, but evaluates global_batch images per call."""
  failures = 0
  with (args.output_dir / (args.path + '.jsonl')).open(
      'w', buffering=1
  ) as stream:
    for start in range(0, len(inputs), global_batch):
      xs, ys = (
          inputs[start : start + global_batch],
          labels[start : start + global_batch],
      )
      began = time.monotonic()
      try:
        results = [validated_logits(v) for v in infer_batch(list(xs))]
        error = None
      except Exception as caught:
        results, error = [None] * len(xs), repr(caught)
      elapsed = time.monotonic() - began
      for offset, (x, label, logits) in enumerate(zip(xs, ys, results)):
        index = start + offset
        row = {
            'index': index,
            'label': int(label),
            'input_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
            'batch_start': start,
            'batch_size': len(xs),
            'batch_elapsed_s': elapsed,
            'elapsed_s': elapsed / len(xs),
        }
        if error is None:
          row.update(logits=logits.tolist(), prediction=int(logits.argmax()))
        else:
          row['error'] = error
          failures += 1
        stream.write(json.dumps(row) + '\n')
        print(
            f"path={args.path} index={index} prediction={row.get('prediction')} label={label} error={row.get('error')}",
            flush=True,
        )
  return int(failures > 0)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--path',
      choices=('plaintext', 'native', 'heir', 'aggregate'),
      required=True,
  )
  parser.add_argument('--count', type=int, default=100)
  parser.add_argument('--dataset-dir', type=Path)
  parser.add_argument(
      '--model',
      choices=tuple(
          f'{f}-{d}k' for f in ('lenet', 'alexnet-tiny') for d in (8, 16, 32)
      ),
      required=True,
  )
  parser.add_argument('--expected-source-sha256')
  parser.add_argument('--validate-only', action='store_true')
  parser.add_argument('--cross-root', type=Path)
  parser.add_argument('--support-dir', type=Path, default=Path(__file__).parent)
  parser.add_argument('--compiled-source', type=Path)
  parser.add_argument('--device', choices=('cpu', 'tpu'), default='tpu')
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument(
      '--devices',
      type=int,
      default=1,
      help='heir path: chips available (default 1: single-chip plan)',
  )
  parser.add_argument(
      '--global-batch',
      type=int,
      help=(
          'heir path: images per call (default: --devices); runs on the '
          'most chips that divide it evenly'
      ),
  )
  args = parser.parse_args()
  if args.global_batch is None:
    args.global_batch = args.devices
  if args.devices < 1 or args.global_batch < 1:
    parser.error('--devices and --global-batch must be positive')
  data_parallel = args.devices > 1 or args.global_batch > 1
  if data_parallel and args.path != 'heir':
    parser.error('--devices/--global-batch apply only to --path heir')
  if args.path == 'aggregate':
    return aggregate(args.output_dir, args.count)
  if args.dataset_dir is None or args.cross_root is None:
    parser.error('--dataset-dir and --cross-root are required')
  if (args.output_dir / (args.path + '.jsonl')).exists():
    raise FileExistsError('phase results already exist')
  os.environ['JAX_PLATFORMS'] = args.device
  sys.path.insert(0, str(args.support_dir.resolve()))
  for path in (
      args.cross_root,
      args.cross_root / 'jaxite_word',
      args.cross_root / 'demos',
  ):
    sys.path.insert(0, str(path.resolve()))
  import numpy as np
  import jax

  jax.config.update('jax_enable_x64', True)
  family, degree = args.model.rsplit('-', 1)
  if family == 'lenet':
    from lenet_he import load_trained_lenet_weights, normalize_mnist_image, lenet_cleartext
    from encrypted_demos import LeNetDemo as Demo

    images, labels, hashes = read_dataset(args.dataset_dir, args.count)
    weights = load_trained_lenet_weights(
        str(args.cross_root / 'demos/maple_data')
    )
    inputs = [
        normalize_mnist_image(x.astype(np.float32) / np.float32(255))
        .astype(np.float32)
        .reshape(1, 1, 28, 28)
        for x in images
    ]
    dataset = 'MNIST'
    names = dict(
        zip(
            ('W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4'),
            (
                'conv1.weight',
                'conv1.bias',
                'conv2.weight',
                'conv2.bias',
                'fc1.weight',
                'fc1.bias',
                'fc2.weight',
                'fc2.bias',
            ),
        )
    )

    def reference(x):
      return lenet_cleartext(
          x.reshape(-1).astype(np.float64),
          *(
              weights[k]
              for k in ('W1', 'W2', 'W3', 'W4', 'b1', 'b2', 'b3', 'b4')
          ),
      )

  else:
    from alexnet_he import load_trained_alexnet_tiny_weights, alexnet_tiny_cleartext, prepare_tiny_args
    from encrypted_demos import AlexNetTinyDemo as Demo

    images, labels, hashes = read_cifar10(args.dataset_dir, args.count)
    weights = load_trained_alexnet_tiny_weights(
        str(args.cross_root / 'demos/maple_data')
    )
    inputs = prepare_cifar_inputs(images)
    dataset = 'CIFAR-10'
    names = dict(
        zip(
            ('W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'Wf', 'bf'),
            (
                'conv1.weight',
                'conv1.bias',
                'conv2.weight',
                'conv2.bias',
                'conv3.weight',
                'conv3.bias',
                'fc.weight',
                'fc.bias',
            ),
        )
    )

    def reference(x):
      return alexnet_tiny_cleartext(
          x.reshape(-1).astype(np.float64), *prepare_tiny_args(weights)
      )

  if weights is None:
    raise FileNotFoundError('trained model weights missing')
  weights = {
      k: v.astype(np.float32).astype(np.float64) for k, v in weights.items()
  }
  args.output_dir.mkdir(parents=True, exist_ok=True)
  metadata = {
      'path': args.path,
      'model': args.model,
      'dataset': dataset,
      'count': args.count,
      'dataset_sha256': hashes,
      'dataset_count': (
          10000
          if family == 'alexnet-tiny'
          else struct.unpack(
              '>II',
              (args.dataset_dir / 't10k-labels-idx1-ubyte').read_bytes()[:8],
          )[1]
      ),
      'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'environment': {
          'jax': jax.__version__,
          'numpy': np.__version__,
          'python': sys.version,
      },
      'device': args.device,
      'devices': args.devices,
      'global_batch': args.global_batch,
      'weight_sha256': {
          k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in weights.items()
      },
  }
  # Preserve the benchmark model's batch dimension in all paths.
  if family == 'alexnet-tiny':
    inputs = inputs[:, None, :, :, :]
  start = time.monotonic()
  if args.path == 'plaintext':
    infer = reference
  else:
    import run_heir_model_benchmark as benchmark

    config = benchmark.load_model_config(args.model, benchmark.DEFAULT_MANIFEST)
    metadata['crypto'] = config['crypto']
    if args.path == 'native':
      from native_alexnet_profiles import get_profile
      from benchmark_native_model import read_native_profile, validate_profile

      profile = get_profile('native-' + degree)
      validate_profile(
          read_native_profile(
              args.cross_root / 'demos/native_alexnet_profiles.py',
              'native-' + degree,
          ),
          config['crypto'],
      )
      demo = Demo(
          runtime_ring_config=profile.ring_config(),
          global_batch=1,
          devices=(jax.devices()[0],),
          dnum=profile.dnum,
      )
      demo.load_weights({names[k]: v for k, v in weights.items()})
      for x in inputs[:3]:
        if not np.allclose(
            np.asarray(demo.cleartext(x[0].astype(np.float64))).reshape(-1),
            reference(x),
            rtol=1e-9,
            atol=1e-8,
        ):
          raise ValueError('native cleartext differs from paired reference')
      if args.validate_only:
        (args.output_dir / 'native-preflight.json').write_text(
            json.dumps(metadata, indent=2) + '\n'
        )
        print('native_cleartext_preflight=PASS', flush=True)
        return 0
      print('phase=prepare_native', flush=True)
      mapping = demo.materialize_mapping()
      from types import SimpleNamespace

      actual = dict(mapping.ctx.parameters)
      actual.update(
          q_towers=list(mapping.ctx.q_towers),
          p_towers=list(mapping.ctx.p_towers),
          r=mapping.ctx.degree_layout[0],
          c=mapping.ctx.degree_layout[1],
          dnum=mapping.ctx.dnum,
          batch=mapping.ctx.batch,
      )
      if float(actual['scaling_factor']) == float(
          config['crypto']['scaling_factor']
      ):
        actual['scaling_factor'] = config['crypto']['scaling_factor']
      benchmark.check_context_parameters(
          SimpleNamespace(parameters=actual), config['crypto']
      )
      metadata['actual_crypto_parameters_match'] = True

      def infer(x):
        return mapping.decrypt_output(
            mapping.execute(mapping.encrypt_input(x[0].astype(np.float64)))
        )

    else:
      if args.compiled_source is None:
        parser.error('--compiled-source required for heir')
      source_hash = hashlib.sha256(
          args.compiled_source.read_bytes()
      ).hexdigest()
      if (
          args.expected_source_sha256 is None
          or source_hash != args.expected_source_sha256
      ):
        raise ValueError(
            'compiled source does not match the benchmark artifact hash'
        )
      metadata['compiled_source_sha256'] = source_hash
      runtime = benchmark.import_runtime(args.cross_root)
      runtime['np'] = np
      module = benchmark.load_generated(
          args.compiled_source.resolve(), config['entry_point']
      )
      benchmark.patch_generated_module(module, runtime)
      entry = config['entry_point']
      ctx, keys, _ = benchmark.prepare_execution(module, config, runtime)
      encrypt = lambda x: getattr(module, entry + '__encrypt__arg0')(
          ctx, {}, x, keys['public_key']
      )
      pre = getattr(module, entry + '__preprocessing')(ctx, {})
      pre = tuple(pre) if isinstance(pre, (tuple, list)) else (pre,)
      print('phase=prepare_heir', flush=True)
      prepare = getattr(module, entry + '__preprocessed__prepare_compiled')
      if data_parallel:
        devices = jax.devices()[: args.devices]
        if len(devices) != args.devices:
          raise ValueError(
              f'requested {args.devices} devices, found {len(jax.devices())}'
          )
        plan = prepare(
            ctx,
            pre,
            (encrypt(inputs[0]),),
            devices=devices,
            global_batch=args.global_batch,
        )
        metadata['devices_used'] = plan.device_count
      else:
        plan = prepare(ctx, pre, (encrypt(inputs[0]),))

      def decode(ct):
        ct = benchmark.unwrap(ct)
        scale = (
            getattr(ct, '_ckks_scale', None) or config['crypto']['output_scale']
        )
        return benchmark.decode(
            module, entry, runtime, ctx, keys, ct, float(scale)
        )

      def infer(x):
        return decode(
            getattr(module, entry + '__preprocessed__execute_compiled')(
                plan, (encrypt(x),)
            )
        )

      def infer_batch(xs):
        encrypted = [(encrypt(x),) for x in xs]
        return [
            decode(ct)
            for ct in getattr(
                module, entry + '__preprocessed__execute_compiled_batch'
            )(plan, encrypted)
        ]

  metadata['preparation_s'] = time.monotonic() - start
  (args.output_dir / (args.path + '-metadata.json')).write_text(
      json.dumps(metadata, indent=2) + '\n'
  )
  failures = 0
  if data_parallel:
    return run_batched(args, inputs, labels, infer_batch, plan.global_batch)
  with (args.output_dir / (args.path + '.jsonl')).open(
      'w', buffering=1
  ) as stream:
    for index, (x, label) in enumerate(zip(inputs, labels)):
      row = {
          'index': index,
          'label': int(label),
          'input_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
      }
      start = time.monotonic()
      try:
        logits = np.asarray(infer(x), dtype=np.float64).reshape(-1)
        if logits.shape != (10,) or not np.isfinite(logits).all():
          raise ValueError('invalid logits: ' + str(logits))
        row.update(logits=logits.tolist(), prediction=int(logits.argmax()))
      except Exception as error:
        row['error'] = repr(error)
        failures += 1
      row['elapsed_s'] = time.monotonic() - start
      stream.write(json.dumps(row) + '\n')
      print(
          f"path={args.path} index={index} prediction={row.get('prediction')} label={label} error={row.get('error')}",
          flush=True,
      )
  return int(failures > 0)


if __name__ == '__main__':
  raise SystemExit(main())
