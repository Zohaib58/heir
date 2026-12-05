#!/bin/bash
# Experiment 3 (multi-TPU scaling), native CROSS v3 (3ca0500): batch 8 on 2/4/8 chips.
D=$HOME/multichip-20261124
N=$D/native
export CROSS_MNIST_DIR=$N/mnist CROSS_REVISION=3ca05001b899f3e9a99f81a5ff179da522c3cd11 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $D/logs
for spec in lenet-8k:lenet-n8192 alexnet-tiny-8k:alexnet-tiny-n8192 lenet-16k:lenet-n16384 alexnet-tiny-16k:alexnet-tiny-n16384 lenet-32k:lenet-n32768 alexnet-tiny-32k:alexnet-tiny-n32768; do
  m=${spec%%:*}
  echo "$(date -u +%FT%TZ) start $m" >> $D/native-queue.log
  timeout 28800 $HOME/venv_multichip/bin/python -u $N/support/benchmark_native_multichip.py --model $m \
    --cross-root $N/cross --support-dir $N/support --device tpu \
    --chip-counts 2,4,8 --global-batch 8 --xprof-dir $D/native-xprof --output-dir $D/native-results \
    > $D/logs/native-$m.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $m exit=$rc" >> $D/native-queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $D/native-queue.log
