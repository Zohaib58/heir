#!/usr/bin/env python3
"""Export a CROSS benchmark model (LeNet, AlexNet-Tiny) as HEIR linalg MLIR.

A model is a sequence of affine layers (conv, average pool, linear) separated
by square activations. Each affine segment between two squares is lowered to a
single matrix-vector product followed by a separate bias add:

  matrix = segment without biases, applied to every unit input vector
  bias   = segment with biases, applied to the zero input

Both are computed in float64 directly from the trained weights, so fused
conv+pool matrices keep full precision, and the model is emitted with f64
types (``--dtype f32`` reproduces the earlier float32 exports). Only the
weight binaries are needed (CROSS ``demos/maple_data``); no CROSS code is used.

By default the weights are first rounded to float32, which is what the
plaintext and native CROSS references the benchmarks compare against use.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

# Placeholder parameters; prepare_model_benchmarks.py substitutes the
# benchmark profile's scheme parameters.
SCHEME_PARAM = """  ckks.schemeParam = #ckks.scheme_param<
    logN = 11,
    Q = [536903681, 536924161, 536952833, 536973313, 536977409, 536989697, 537026561, 537047041, 537071617],
    P = [2147565569, 2147573761, 2147577857, 2147721217],
    logDefaultScale = 58
  >"""


@dataclasses.dataclass(frozen=True)
class Conv:
  weight: str
  bias: str
  shape: tuple[int, int, int, int]  # (out, in, kh, kw)
  stride: int
  pad: int


@dataclasses.dataclass(frozen=True)
class AvgPool:
  kernel: int


@dataclasses.dataclass(frozen=True)
class Linear:
  weight: str
  bias: str
  shape: tuple[int, int]  # (out, in)


class Square:
  pass


@dataclasses.dataclass(frozen=True)
class Model:
  entry: str
  input_shape: tuple[int, ...]  # (C, H, W)
  files: dict[str, str]
  layers: tuple


MODELS = {
    'lenet': Model(
        entry='lenet',
        input_shape=(1, 28, 28),
        files={
            'W1': 'lenet_conv1_W.bin',
            'b1': 'lenet_conv1_b.bin',
            'W2': 'lenet_conv2_W.bin',
            'b2': 'lenet_conv2_b.bin',
            'W3': 'lenet_fc1_W.bin',
            'b3': 'lenet_fc1_b.bin',
            'W4': 'lenet_fc2_W.bin',
            'b4': 'lenet_fc2_b.bin',
        },
        layers=(
            Conv('W1', 'b1', (4, 1, 5, 5), stride=2, pad=2),
            Square(),
            Conv('W2', 'b2', (8, 4, 5, 5), stride=2, pad=2),
            Square(),
            Linear('W3', 'b3', (32, 392)),
            Square(),
            Linear('W4', 'b4', (10, 32)),
        ),
    ),
    'alexnet-tiny': Model(
        entry='alexnet_tiny',
        input_shape=(3, 16, 16),
        files={
            'W1': 'alexnet_tiny_conv1_W.bin',
            'b1': 'alexnet_tiny_conv1_b.bin',
            'W2': 'alexnet_tiny_conv2_W.bin',
            'b2': 'alexnet_tiny_conv2_b.bin',
            'W3': 'alexnet_tiny_conv3_W.bin',
            'b3': 'alexnet_tiny_conv3_b.bin',
            'Wf': 'alexnet_tiny_fc_W.bin',
            'bf': 'alexnet_tiny_fc_b.bin',
        },
        layers=(
            Conv('W1', 'b1', (4, 3, 3, 3), stride=1, pad=1),
            AvgPool(2),
            Square(),
            Conv('W2', 'b2', (8, 4, 3, 3), stride=1, pad=1),
            AvgPool(2),
            Square(),
            Conv('W3', 'b3', (16, 8, 3, 3), stride=1, pad=1),
            AvgPool(2),
            Square(),
            Linear('Wf', 'bf', (10, 64)),
        ),
    ),
}


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def load_weights(model: Model, weights_dir: Path, float32_weights: bool):
  shapes = {}
  for layer in model.layers:
    if isinstance(layer, (Conv, Linear)):
      shapes[layer.weight] = layer.shape
      shapes[layer.bias] = (layer.shape[0],)
  weights, sources = {}, {}
  for name, filename in model.files.items():
    path = weights_dir / filename
    values = np.fromfile(path, dtype=np.float64)
    if values.size != int(np.prod(shapes[name])):
      raise ValueError(
          f'{path}: expected {np.prod(shapes[name])} values, got {values.size}'
      )
    if not np.all(np.isfinite(values)):
      raise ValueError(f'{path}: contains non-finite values')
    if float32_weights:
      values = values.astype(np.float32).astype(np.float64)
    weights[name] = values.reshape(shapes[name])
    sources[filename] = {'shape': list(shapes[name]), 'sha256': sha256(path)}
  return weights, sources


def apply_layer(layer, x: np.ndarray, weights, with_bias: bool) -> np.ndarray:
  """Applies an affine layer to a batch x of shape (N, ...), in float64."""
  if isinstance(layer, Conv):
    w = weights[layer.weight]
    out_ch, _, kh, kw = layer.shape
    s, p = layer.stride, layer.pad
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    ho = (x.shape[2] + 2 * p - kh) // s + 1
    wo = (x.shape[3] + 2 * p - kw) // s + 1
    y = np.zeros((x.shape[0], out_ch, ho, wo))
    for u in range(kh):
      for v in range(kw):
        window = xp[
            :, :, u : u + s * (ho - 1) + 1 : s, v : v + s * (wo - 1) + 1 : s
        ]
        y += np.einsum('oc,ncij->noij', w[:, :, u, v], window)
    if with_bias:
      y += weights[layer.bias][None, :, None, None]
    return y
  if isinstance(layer, AvgPool):
    k = layer.kernel
    # Sum each window in row-major order, as CROSS's cleartext pool does.
    y = 0.0
    for u in range(k):
      for v in range(k):
        y = y + x[:, :, u::k, v::k]
    return y * (1.0 / (k * k))
  if isinstance(layer, Linear):
    y = x.reshape(x.shape[0], -1) @ weights[layer.weight].T
    if with_bias:
      y = y + weights[layer.bias]
    return y
  raise TypeError(layer)


def segments(model: Model):
  """Splits the layers into affine segments; yields (layers, squared)."""
  current = []
  for layer in model.layers:
    if isinstance(layer, Square):
      yield current, True
      current = []
    else:
      current.append(layer)
  if current:
    yield current, False


def lower(model: Model, weights):
  """Returns [(matrix, bias, squared)] for each affine segment."""
  shape = model.input_shape
  lowered = []
  for layers, squared in segments(model):
    size = int(np.prod(shape))
    basis = np.eye(size).reshape(size, *shape)
    zero = np.zeros((1, *shape))
    for layer in layers:
      basis = apply_layer(layer, basis, weights, with_bias=False)
      zero = apply_layer(layer, zero, weights, with_bias=True)
    lowered.append((
        np.ascontiguousarray(basis.reshape(size, -1).T),
        zero.reshape(-1),
        squared,
    ))
    shape = basis.shape[1:]
  return lowered


def reference(model: Model, weights, x: np.ndarray) -> np.ndarray:
  y = x[None]
  for layer in model.layers:
    y = (
        y * y
        if isinstance(layer, Square)
        else apply_layer(layer, y, weights, with_bias=True)
    )
  return y.reshape(-1)


def verify(model: Model, weights, lowered, seed=42, trials=3) -> dict:
  """Checks the matrix form against the layer-by-layer model in float64."""
  rng = np.random.default_rng(seed)
  worst = 0.0
  for _ in range(trials):
    x = rng.normal(0.0, 0.25, model.input_shape)
    y = x.reshape(-1)
    for matrix, bias, squared in lowered:
      y = matrix @ y + bias
      if squared:
        y = y * y
    expected = reference(model, weights, x)
    worst = max(
        worst,
        float(
            np.max(np.abs(y - expected)) / max(1.0, np.max(np.abs(expected)))
        ),
    )
  if worst > 1e-12:
    raise ValueError(
        'matrix lowering disagrees with the layer model: relative error'
        f' {worst:.3e}'
    )
  return {'seed': seed, 'trials': trials, 'max_relative_error': worst}


def format_dense(values: np.ndarray, dtype: str) -> str:
  if dtype == 'f32':
    fmt = lambda v: f'{float(np.float32(v)):.9e}'
  else:
    fmt = lambda v: f'{float(v):.16e}'
  if values.ndim == 1:
    return '[' + ', '.join(fmt(v) for v in values) + ']'
  return (
      '[\n'
      + ',\n'.join('      ' + format_dense(row, dtype) for row in values)
      + '\n    ]'
  )


def emit_layer(
    name, input_name, input_size, output_size, weight, bias, squared, t
) -> str:
  vec = lambda n: f'tensor<{n}x{t}>'
  text = f"""
    %{name}_matvec = linalg.matvec
        ins(%{weight}, %{input_name} : tensor<{output_size}x{input_size}x{t}>, {vec(input_size)})
        outs(%zero_{name} : {vec(output_size)}) -> {vec(output_size)}
    %{name}_matvec_barrier_empty = tensor.empty() : {vec(output_size)}
    %{name}_matvec_barrier = tensor.insert_slice %{name}_matvec into %{name}_matvec_barrier_empty[0] [{output_size}] [1]
        : {vec(output_size)} into {vec(output_size)}
    %{name}_bias_empty = tensor.empty() : {vec(output_size)}
    %{name} = linalg.generic {{
        indexing_maps = [#map1d, #map1d, #map1d],
        iterator_types = ["parallel"]}}
        ins(%{name}_matvec_barrier, %{bias} : {vec(output_size)}, {vec(output_size)})
        outs(%{name}_bias_empty : {vec(output_size)}) {{
    ^bb0(%acc: {t}, %bias: {t}, %out: {t}):
      %sum = arith.addf %acc, %bias : {t}
      linalg.yield %sum : {t}
    }} -> {vec(output_size)}
"""
  if not squared:
    return text
  return text + f"""
    %{name}_barrier_empty = tensor.empty() : {vec(output_size)}
    %{name}_barrier = tensor.insert_slice %{name} into %{name}_barrier_empty[0] [{output_size}] [1]
        : {vec(output_size)} into {vec(output_size)}
    %square_{name}_empty = tensor.empty() : {vec(output_size)}
    %square_{name} = linalg.generic {{
        indexing_maps = [#map1d, #map1d],
        iterator_types = ["parallel"]}}
        ins(%{name}_barrier : {vec(output_size)})
        outs(%square_{name}_empty : {vec(output_size)}) {{
    ^bb0(%in: {t}, %out: {t}):
      %mul = arith.mulf %in, %in : {t}
      linalg.yield %mul : {t}
    }} -> {vec(output_size)}
"""


def render(model: Model, lowered, sources, dtype: str) -> str:
  t = dtype
  names = [f'layer{i + 1}' for i in range(len(lowered) - 1)] + ['logits']
  declarations, zeros, body = [], [], []
  input_name, input_size = 'flat_input', int(np.prod(model.input_shape))
  for i, (name, (matrix, bias, squared)) in enumerate(zip(names, lowered)):
    rows, cols = matrix.shape
    declarations.append(
        f'    %w{i + 1} = arith.constant dense<{format_dense(matrix, t)}> :'
        f' tensor<{rows}x{cols}x{t}>'
    )
    declarations.append(
        f'    %b{i + 1} = arith.constant dense<{format_dense(bias, t)}> :'
        f' tensor<{rows}x{t}>'
    )
    zeros.append(
        f'    %zero_{name} = arith.constant dense<0.000000e+00> :'
        f' tensor<{rows}x{t}>'
    )
    body.append(
        emit_layer(
            name,
            input_name,
            input_size,
            rows,
            f'w{i + 1}',
            f'b{i + 1}',
            squared,
            t,
        )
    )
    input_name, input_size = f'square_{name}', rows
  input_type = 'tensor<1x' + 'x'.join(map(str, model.input_shape)) + f'x{t}>'
  digest = hashlib.sha256(
      json.dumps(sources, sort_keys=True).encode()
  ).hexdigest()
  return f"""// Exported by tests/CROSS/export_model_mlir.py from CROSS trained binaries.
// Source manifest digest: {digest}
#map1d = affine_map<(d0) -> (d0)>

module attributes {{
  scheme.ckks,
{SCHEME_PARAM}
}} {{
  func.func @{model.entry}(
      %input: {input_type} {{secret.secret}}) -> tensor<{lowered[-1][0].shape[0]}x{t}> {{
{chr(10).join(declarations)}

    %flat_input = tensor.collapse_shape %input [[0, 1, 2, 3]]
        : {input_type} into tensor<{int(np.prod(model.input_shape))}x{t}>
{chr(10).join(zeros)}
{''.join(body)}
    return %logits : tensor<{lowered[-1][0].shape[0]}x{t}>
  }}
}}
"""


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('--model', choices=sorted(MODELS), required=True)
  parser.add_argument(
      '--weights-dir',
      type=Path,
      required=True,
      help='directory with the trained .bin weights (CROSS demos/maple_data)',
  )
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--dtype', choices=('f64', 'f32'), default='f64')
  parser.add_argument(
      '--float64-weights',
      action='store_true',
      help=(
          'use the float64 weights as stored instead of rounding them to'
          ' float32'
      ),
  )
  args = parser.parse_args()

  model = MODELS[args.model]
  weights, sources = load_weights(
      model, args.weights_dir, not args.float64_weights
  )
  lowered = lower(model, weights)
  verification = verify(model, weights, lowered)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(render(model, lowered, sources, args.dtype))
  metadata = {
      'model': args.model,
      'entry_point': model.entry,
      'dtype': args.dtype,
      'float32_weights': not args.float64_weights,
      'input_shape': [1, *model.input_shape],
      'layers': [
          {'matrix': list(m.shape), 'squared': s} for m, _, s in lowered
      ],
      'sources': sources,
      'verification': verification,
  }
  args.output.with_suffix('.metadata.json').write_text(
      json.dumps(metadata, indent=2) + '\n'
  )
  print(
      f'wrote {args.output} ({args.dtype}); max relative error vs layer model '
      f'{verification["max_relative_error"]:.3e}'
  )


if __name__ == '__main__':
  main()
