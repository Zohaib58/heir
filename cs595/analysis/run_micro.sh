#!/bin/bash
# One process per chip; each process gets its own libtpu flags.
D=$HOME/multichip-laxmap-20261124; E=$HOME/mac-exp-20261126; cd $E; mkdir -p results logs
export CROSS_MNIST_DIR=$D/mnist PYTHONUNBUFFERED=1
run() {  # chip label terms batches variants extra_flags
  TPU_VISIBLE_CHIPS=$1 TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 \
  LIBTPU_INIT_ARGS="--xla_tpu_use_enhanced_launch_barrier=true $6" \
  timeout 7200 $HOME/venv_multichip/bin/python -u $E/mac_bench.py --program $D/heir/programs/lenet-n8192_raw_compiled.py \
    --model lenet-8k --support-dir $D/support --cross-root $D/cross --terms $3 --batches $4 --variants $5 \
    --repeats 15 --out results/$2.json --label $2 --dump-hlo-dir hlo > logs/$2.log 2>&1
  echo "$(date -u +%FT%TZ) done $2 rc=$?" >> logs/queue.log
}
run 0 default 64,16,4 1,2,4,8 fused,split16,split8 "" &
run 1 vmem65536 64,4 1,8 fused "--xla_tpu_override_vmem_size_kib=65536" &
run 2 vmem32768 64,4 1,8 fused "--xla_tpu_override_vmem_size_kib=32768" &
run 3 vmem16384 64,4 1,8 fused "--xla_tpu_override_vmem_size_kib=16384" &
run 4 vmem8192 64,4 1,8 fused "--xla_tpu_override_vmem_size_kib=8192" &
run 5 scoped65536 64 1,8 fused "--xla_tpu_scoped_vmem_limit_kib=65536" &
run 6 scoped16384 64 1,8 fused "--xla_tpu_scoped_vmem_limit_kib=16384" &
wait
echo "$(date -u +%FT%TZ) all done" >> logs/queue.log
