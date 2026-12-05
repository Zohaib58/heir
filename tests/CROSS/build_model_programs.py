#!/usr/bin/env python3
"""Build prepared JaxiteWord (CROSS) programs for the benchmark models.

For each model and ring degree this runs, with no manual steps:

  trained weights --export_model_mlir.py--> f64 linalg MLIR
    --heir-opt (torch-linalg-to-ckks ... preprocessing-to-memref)--> *_jaxite_memref.mlir
    --heir-opt (outline compiled regions)--> *_raw_compiled.mlir
    --heir-translate --emit-jaxiteword--> *_raw_compiled.py

The CKKS parameters come from a benchmark parameter catalog
(benchmark_params.json). Run from anywhere after building
//tools:heir-opt and //tools:heir-translate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import py_compile
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import export_model_mlir  # pylint: disable=wrong-import-position

# Model -> (output directory name, {ring degree: parameter profile}).
MODELS = {
    'lenet': ('lenet', {8192: 'cd2-8k', 16384: 'cd2-16k', 32768: 'cd2-32k'}),
    'alexnet-tiny': (
        'alexnet',
        {8192: 'cd2-8k', 16384: 'cd2-16k', 32768: 'cd2-32k'},
    ),
}
HE_OPERATION = re.compile(
    r'\bjaxiteword\.(?:mul_plain|rot|add_plain|add|mod_reduce|level_reduce|'
    r'mul_no_relin|relin|mul|square)\b'
)


def scheme_param(profile: dict) -> str:
  degree = int(profile['degree'])
  if degree <= 0 or degree & (degree - 1):
    raise ValueError(f'degree must be a positive power of two: {degree}')
  if int(profile['slot_count']) * 2 != degree:
    raise ValueError(f'slot count must equal degree/2 for degree {degree}')
  if int(profile['r']) * int(profile['c']) != degree:
    raise ValueError(f'r*c must equal degree for degree {degree}')
  q = ', '.join(str(value) for value in profile['q_towers'])
  p = ', '.join(str(value) for value in profile['p_towers'])
  return (
      '  ckks.schemeParam = #ckks.scheme_param<\n'
      f'    logN = {int(math.log2(degree))},\n'
      f'    Q = [{q}],\n'
      f'    P = [{p}],\n'
      f'    logDefaultScale = {int(profile["log_default_scale"])}\n'
      '  >'
  )


def run(command, log):
  if log is not None:
    print('+ ' + ' '.join(map(str, command)), file=log, flush=True)
  subprocess.run([str(c) for c in command], stdout=log, stderr=log, check=True)


def build(
    model: str,
    profile: dict,
    weights_dir: Path,
    output: Path,
    heir_root: Path = ROOT,
    dtype: str = 'f64',
    log=None,
) -> Path:
  """Builds output (a *_raw_compiled.py) for one model and parameter profile."""
  spec = export_model_mlir.MODELS[model]
  if not isinstance(profile.get('scaling_factor'), int):
    raise ValueError(
        'profile scaling_factor must be the exact integer from the catalog'
    )
  weights, _ = export_model_mlir.load_weights(
      spec, weights_dir, float32_weights=True
  )
  lowered = export_model_mlir.lower(spec, weights)
  export_model_mlir.verify(spec, weights, lowered)
  sources = {name: str(weights_dir / name) for name in spec.files.values()}
  text = export_model_mlir.render(spec, lowered, sources, dtype)
  text = text.replace(export_model_mlir.SCHEME_PARAM, scheme_param(profile), 1)

  prefix = output.parent / output.name.removesuffix('_raw_compiled.py')
  if prefix.name == output.name:
    raise ValueError(f'output must end in _raw_compiled.py: {output}')
  output.parent.mkdir(parents=True, exist_ok=True)
  model_mlir = prefix.with_name(prefix.name + '.mlir')
  lowered_mlir = prefix.with_name(prefix.name + '_jaxite_memref.mlir')
  outlined_mlir = output.with_suffix('.mlir')
  model_mlir.write_text(text)

  heir_opt = heir_root / 'bazel-bin/tools/heir-opt'
  heir_translate = heir_root / 'bazel-bin/tools/heir-translate'
  crypto = (
      f'entry-function={spec.entry} dnum={profile["dnum"]} '
      f'r={profile["r"]} c={profile["c"]} '
      f'composite-degree={profile["composite_degree"]} '
      f'scaling-factor={profile["scaling_factor"]}'
  )
  run(
      [
          heir_opt,
          '--annotate-module=backend=jaxiteword scheme=ckks',
          (
              f'--torch-linalg-to-ckks=min-slot-count={profile["slot_count"]} unroll-fhe-kernel-loops=true'
          ),
          '--ckks-to-lwe',
          '--lwe-to-jaxiteword',
          '--jaxiteword-annotate-encode-rescale-levels',
          f'--jaxiteword-configure-crypto-context={crypto}',
          '--preprocessing-to-memref',
          model_mlir,
          '-o',
          lowered_mlir,
      ],
      log,
  )
  run(
      [
          heir_opt,
          '--allow-unregistered-dialect',
          '--jaxiteword-annotate-encode-rescale-levels',
          (
              '--jaxiteword-outline-compiled-regions=maximum-operations=100000'
              ' maximum-regions=1'
          ),
          lowered_mlir,
          '-o',
          outlined_mlir,
      ],
      log,
  )
  if HE_OPERATION.findall(lowered_mlir.read_text()) != HE_OPERATION.findall(
      outlined_mlir.read_text()
  ):
    raise ValueError('outlining changed the HE operation sequence')
  run(
      [
          heir_translate,
          '--allow-unregistered-dialect',
          '--emit-jaxiteword',
          outlined_mlir,
          '-o',
          output,
      ],
      log,
  )
  py_compile.compile(str(output), doraise=True)
  return output


def output_path(model: str, degree: int, output_root: Path = HERE) -> Path:
  directory, _ = MODELS[model]
  # Not generated-prepared-benchmark/: that holds the frozen programs the
  # October benchmarks ran, which must stay unchanged.
  return (
      output_root
      / directory
      / 'generated-from-weights'
      / f'{model}-n{degree}_raw_compiled.py'
  )


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--model',
      action='append',
      choices=sorted(MODELS),
      help='model to build; repeatable (default: all)',
  )
  parser.add_argument(
      '--degree',
      action='append',
      type=int,
      help='ring degree to build; repeatable (default: all)',
  )
  parser.add_argument(
      '--params',
      type=Path,
      default=HERE / 'benchmark_params.json',
      help='benchmark parameter catalog',
  )
  parser.add_argument(
      '--weights-dir',
      type=Path,
      required=True,
      help='directory with the trained .bin weights (CROSS demos/maple_data)',
  )
  parser.add_argument(
      '--output-root',
      type=Path,
      default=HERE,
      help='writes <root>/<model dir>/generated-from-weights/',
  )
  parser.add_argument('--dtype', choices=('f64', 'f32'), default='f64')
  args = parser.parse_args()

  profiles = json.loads(args.params.read_text())['profiles']
  for model in args.model or MODELS:
    _, degrees = MODELS[model]
    for degree in args.degree or degrees:
      if degree not in degrees:
        raise ValueError(f'{model} has no profile for degree {degree}')
      output = output_path(model, degree, args.output_root)
      build(
          model,
          profiles[degrees[degree]],
          args.weights_dir,
          output,
          dtype=args.dtype,
          log=sys.stderr,
      )
      print(f'built {output}', flush=True)


if __name__ == '__main__':
  main()
