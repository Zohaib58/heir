#!/bin/bash
# lax.map 32K models on tpu-vm-A (split from tpu-vm-B's queue).
D=$HOME/multichip-laxmap-20261124
S=$HOME/precision-f64-20261122/prepared/heir/tests/CROSS
C=$HOME/fresh-programs-20261123/prepared/cross
export CROSS_MNIST_DIR=$HOME/fresh-programs-20261123/prepared/mnist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $D/logs
for spec in lenet-32k:lenet-n32768 alexnet-tiny-32k:alexnet-tiny-n32768; do
  m=${spec%%:*}
  echo "$(date -u +%FT%TZ) start $m" >> $D/laxmap-queue.log
  timeout 28800 $HOME/venv_precision/bin/python -u $D/heir/benchmark_data_parallel.py --model $m \
    --compiled-source $D/heir/programs/${spec#*:}_raw_compiled.py --support-dir $S --cross-root $C --device tpu \
    --chip-counts 2,4,8 --global-batch 8 --xprof-dir $D/laxmap-xprof --output-dir $D/laxmap-results \
    > $D/logs/laxmap-$m.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $m exit=$rc" >> $D/laxmap-queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $D/laxmap-queue.log
