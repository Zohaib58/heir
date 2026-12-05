#!/bin/bash
# Experiment 3 (multi-TPU scaling), HEIR prepared: batch 8 on 2/4/8 chips.
D=$HOME/multichip-20261124
P=$D/heir/programs
S=$HOME/precision-f64-20261122/prepared/heir/tests/CROSS
C=$HOME/fresh-programs-20261123/prepared/cross
export CROSS_MNIST_DIR=$HOME/fresh-programs-20261123/prepared/mnist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $D/logs
for spec in lenet-8k:lenet-n8192 alexnet-tiny-8k:alexnet-tiny-n8192 lenet-16k:lenet-n16384 alexnet-tiny-16k:alexnet-tiny-n16384 lenet-32k:lenet-n32768 alexnet-tiny-32k:alexnet-tiny-n32768; do
  m=${spec%%:*}; src=$P/${spec#*:}_raw_compiled.py
  echo "$(date -u +%FT%TZ) start $m" >> $D/heir-queue.log
  timeout 28800 $HOME/venv_precision/bin/python -u $D/heir/benchmark_data_parallel.py --model $m \
    --compiled-source $src --support-dir $S --cross-root $C --device tpu \
    --chip-counts 2,4,8 --global-batch 8 --xprof-dir $D/heir-xprof --output-dir $D/heir-results \
    > $D/logs/heir-$m.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $m exit=$rc" >> $D/heir-queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $D/heir-queue.log
