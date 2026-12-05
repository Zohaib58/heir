#!/bin/bash
# Single-chip (batch 1) whole-run XProf traces of the six HEIR from-weights
# programs, one config at a time on chip 0.
D=$HOME/singlechip-trace-20261124
export CROSS_MNIST_DIR=$D/mnist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export TPU_VISIBLE_CHIPS=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1
mkdir -p $D/logs
for spec in lenet-8k:lenet-n8192 alexnet-tiny-8k:alexnet-tiny-n8192 lenet-16k:lenet-n16384 alexnet-tiny-16k:alexnet-tiny-n16384 lenet-32k:lenet-n32768 alexnet-tiny-32k:alexnet-tiny-n32768; do
  m=${spec%%:*}; src=$D/heir/programs/${spec#*:}_raw_compiled.py
  echo "$(date -u +%FT%TZ) start $m" >> $D/trace-queue.log
  timeout 28800 $HOME/venv_multichip/bin/python -u $D/trace_single_chip_heir.py --model $m \
    --compiled-source $src --support-dir $D/support --cross-root $D/cross --device tpu \
    --xprof-dir $D/xprof --output $D/results/$m.json > $D/logs/trace-$m.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $m exit=$rc" >> $D/trace-queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $D/trace-queue.log
