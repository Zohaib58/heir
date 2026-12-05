#!/bin/bash
# Experiment 3, HEIR prepared with lax.map within each chip: batch 8 on 2/4/8 chips.
D=$HOME/multichip-laxmap-20261124
export CROSS_MNIST_DIR=$D/mnist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $D/logs
for spec in lenet-8k:lenet-n8192 alexnet-tiny-8k:alexnet-tiny-n8192 lenet-16k:lenet-n16384 alexnet-tiny-16k:alexnet-tiny-n16384 lenet-32k:lenet-n32768 alexnet-tiny-32k:alexnet-tiny-n32768; do
  m=${spec%%:*}; src=$D/heir/programs/${spec#*:}_raw_compiled.py
  echo "$(date -u +%FT%TZ) start $m" >> $D/laxmap-queue.log
  timeout 28800 $HOME/venv_multichip/bin/python -u $D/heir/benchmark_data_parallel.py --model $m \
    --compiled-source $src --support-dir $D/support --cross-root $D/cross --device tpu \
    --chip-counts 2,4,8 --global-batch 8 --xprof-dir $D/laxmap-xprof --output-dir $D/laxmap-results \
    > $D/logs/laxmap-$m.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $m exit=$rc" >> $D/laxmap-queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $D/laxmap-queue.log
