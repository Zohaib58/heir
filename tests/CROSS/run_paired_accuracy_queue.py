#!/usr/bin/env python3
"""Run paired full-dataset validation sequentially in a durable VM process."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def now():
  return datetime.now(timezone.utc).isoformat()


def save(path, value):
  temporary = path.with_suffix('.tmp')
  temporary.write_text(json.dumps(value, indent=2) + '\n')
  temporary.replace(path)


def run(command, log_path, timeout, env):
  with log_path.open('w') as log:
    process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    try:
      return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
      os.killpg(process.pid, signal.SIGTERM)
      try:
        process.wait(timeout=20)
      except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
      return 124


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--deployment', type=Path, required=True)
  parser.add_argument('--config', type=Path, required=True)
  parser.add_argument('--preflight-only', action='store_true')
  args = parser.parse_args()
  root = args.deployment.resolve()
  config = json.loads(args.config.read_text())
  results = root / 'results'
  results.mkdir(exist_ok=True)
  state_path = results / 'campaign.json'
  state = (
      json.loads(state_path.read_text())
      if state_path.exists()
      else {**config, 'created': now(), 'jobs': {}, 'status': 'PREPARING'}
  )
  env = dict(
      os.environ,
      PYTHONUNBUFFERED='1',
      OMP_NUM_THREADS='2',
      OPENBLAS_NUM_THREADS='2',
  )
  runner = root / 'paired_model_accuracy.py'
  if hashlib.sha256(runner.read_bytes()).hexdigest() != config['runner_sha256']:
    raise ValueError('runner differs from the campaign snapshot')

  def command(model, mode, out, preflight=False):
    family, degree = model.rsplit('-', 1)
    implementation = 'prepared' if mode == 'heir' else 'native'
    support = root / implementation / 'heir/tests/CROSS'
    dataset = root / 'datasets' / ('mnist' if family == 'lenet' else 'cifar10')
    cmd = [
        sys.executable,
        '-u',
        str(runner),
        '--model',
        model,
        '--path',
        mode,
        '--count',
        str(3 if preflight else config['count']),
        '--device',
        'cpu' if preflight or mode == 'plaintext' else 'tpu',
        '--dataset-dir',
        str(dataset),
        '--cross-root',
        str(root / implementation / 'cross'),
        '--support-dir',
        str(support),
        '--output-dir',
        str(out),
    ]
    if mode == 'heir':
      source = root / 'prepared' / config['artifacts'][model]['source']
      expected = config['artifacts'][model]['sha256']
      if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError('benchmark artifact hash mismatch: ' + model)
      cmd += [
          '--compiled-source',
          str(source),
          '--expected-source-sha256',
          expected,
      ]
    if preflight:
      cmd += ['--validate-only']
    return cmd

  with (Path.home() / '.heir-prepared-benchmark.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for model in config['models']:
      out = results / model
      out.mkdir(exist_ok=True)
      source = root / 'prepared' / config['artifacts'][model]['source']
      if (
          hashlib.sha256(source.read_bytes()).hexdigest()
          != config['artifacts'][model]['sha256']
      ):
        raise ValueError('benchmark artifact changed: ' + model)
      preflight_dir = out / 'preflight'
      preflight_dir.mkdir(exist_ok=True)
      code = run(
          command(model, 'native', preflight_dir, preflight=True),
          out / 'preflight.log',
          600,
          env,
      )
      if code:
        state.update(
            status='PREFLIGHT_FAILED',
            error=model,
            exit_code=code,
            updated=now(),
        )
        save(state_path, state)
        return code
      state.setdefault('preflight', {})[model] = 'PASS'
      save(state_path, state)
    if args.preflight_only:
      state.update(status='PREFLIGHT_PASS', updated=now())
      save(state_path, state)
      return 0
    state.update(status='RUNNING', updated=now())
    save(state_path, state)
    for model in config['models']:
      out = results / model
      for mode in ('plaintext', 'native', 'heir'):
        job = model + '/' + mode
        previous = state['jobs'].get(job, {})
        records = out / (mode + '.jsonl')
        if previous.get('status') == 'COMPLETE':
          continue
        if records.exists():
          raise RuntimeError(f'partial phase requires explicit recovery: {job}')
        cmd = command(model, mode, out)
        state['jobs'][job] = {
            'status': 'RUNNING',
            'started': now(),
            'command': cmd,
        }
        state.update(current=job, updated=now())
        save(state_path, state)
        print('START', job, flush=True)
        code = run(cmd, out / (mode + '.log'), config['phase_timeout_s'], env)
        count = sum(1 for _ in records.open()) if records.exists() else 0
        state['jobs'][job].update(
            status='COMPLETE'
            if code == 0 and count == config['count']
            else 'FAILED',
            exit_code=code,
            records=count,
            finished=now(),
        )
        (out / (mode + '.exit')).write_text(str(code) + '\n')
        save(state_path, state)
        print('END', job, 'exit=', code, 'records=', count, flush=True)
      if all(
          (out / (mode + '.jsonl')).exists()
          for mode in ('plaintext', 'native', 'heir')
      ):
        aggregate = [
            sys.executable,
            str(runner),
            '--model',
            model,
            '--path',
            'aggregate',
            '--count',
            str(config['count']),
            '--output-dir',
            str(out),
        ]
        code = run(aggregate, out / 'aggregate.log', 300, env)
        state.setdefault('models_results', {})[model] = {'aggregate_exit': code}
        metrics = out / 'metrics.json'
        if metrics.exists():
          state['models_results'][model]['metrics'] = json.loads(
              metrics.read_text()
          )
        save(state_path, state)
    failed = any(j['status'] != 'COMPLETE' for j in state['jobs'].values())
    failed |= any(
        state.get('models_results', {}).get(m, {}).get('aggregate_exit') != 0
        for m in config['models']
    )
    state.update(
        status='COMPLETE_WITH_FAILURES' if failed else 'COMPLETE',
        finished=now(),
        current=None,
    )
    save(state_path, state)
    return int(failed)


if __name__ == '__main__':
  raise SystemExit(main())
