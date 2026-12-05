#!/usr/bin/env python3
"""Mirror queue progress and collect completed model reports from a TPU VM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--node', required=True)
  parser.add_argument('--deployment', required=True)
  parser.add_argument('--output-dir', type=Path, required=True)
  args = parser.parse_args()
  if not re.fullmatch(
      r'[A-Za-z0-9/_-]+', args.deployment
  ) or not args.deployment.startswith('/home/'):
    parser.error('deployment must be an absolute VM home path')
  common = [
      '--project=' + os.environ['TPU_PROJECT'],
      '--zone=' + os.environ['TPU_ZONE'],
  ]
  args.output_dir.mkdir(parents=True, exist_ok=True)
  collected = set()

  def ssh(command):
    result = subprocess.run(
        [
            'gcloud',
            'compute',
            'tpus',
            'tpu-vm',
            'ssh',
            args.node,
            *common,
            '--command',
            command,
        ],
        text=True,
        capture_output=True,
        timeout=90,
    )
    if result.returncode:
      raise RuntimeError(result.stderr.strip())
    return result.stdout

  def atomic_json(name, value):
    path = args.output_dir / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

  while True:
    try:
      state = json.loads(
          ssh('cat ' + shlex.quote(args.deployment + '/results/campaign.json'))
      )
      atomic_json('campaign.json', state)
      current = state.get('current')
      progress = {
          'status': state['status'],
          'current': current,
          'collected': sorted(collected),
      }
      if current and re.fullmatch(
          r'(alexnet-tiny|lenet)-(8|16|32)k/(plaintext|native|heir)', current
      ):
        text = ssh(
            'wc -l '
            + shlex.quote(args.deployment + '/results/' + current + '.jsonl')
            + ' 2>/dev/null || true'
        )
        progress['current_records'] = (
            int(text.split()[0]) if text.strip() else 0
        )
      atomic_json('progress.json', progress)
      print(json.dumps(progress), flush=True)
      for model in state['models']:
        if not re.fullmatch(r'(alexnet-tiny|lenet)-(8|16|32)k', model):
          raise ValueError('invalid model name')
        jobs = [
            state['jobs'].get(model + '/' + mode, {})
            for mode in ('plaintext', 'native', 'heir')
        ]
        if model in collected or not all(
            j.get('status') in ('COMPLETE', 'FAILED') for j in jobs
        ):
          continue
        if current and current.startswith(model + '/'):
          continue
        archive = args.deployment + '/' + model + '-results.tar.gz'
        checksum = ssh(
            'tar -czf '
            + shlex.quote(archive)
            + ' -C '
            + shlex.quote(args.deployment + '/results')
            + ' '
            + shlex.quote(model)
            + ' && sha256sum '
            + shlex.quote(archive)
        ).split()[0]
        local = args.output_dir / (model + '-results.tar.gz')
        subprocess.run(
            [
                'gcloud',
                'compute',
                'tpus',
                'tpu-vm',
                'scp',
                args.node + ':' + archive,
                str(local),
                *common,
            ],
            check=True,
            timeout=180,
        )
        if hashlib.sha256(local.read_bytes()).hexdigest() != checksum:
          raise ValueError('archive checksum mismatch')
        with tarfile.open(local) as tar:
          for member in tar.getmembers():
            path = Path(member.name)
            if (
                path.is_absolute()
                or '..' in path.parts
                or member.issym()
                or member.islnk()
            ):
              raise ValueError('unexpected archive entry')
          tar.extractall(args.output_dir, filter='data')
        collected.add(model)
        print('COLLECTED', model, checksum, flush=True)
      progress['collected'] = sorted(collected)
      atomic_json('progress.json', progress)
      if state['status'] in (
          'COMPLETE',
          'COMPLETE_WITH_FAILURES',
          'PREFLIGHT_FAILED',
      ):
        return int(state['status'] != 'COMPLETE')
    except (
        RuntimeError,
        subprocess.SubprocessError,
        json.JSONDecodeError,
    ) as error:
      print('Will retry:', str(error), flush=True)
    time.sleep(60)


if __name__ == '__main__':
  raise SystemExit(main())
