#!/bin/bash
# Fusion-restriction matrix (Dec 3): {AlexNet-Tiny, LeNet} x {8K,16K,32K} x {gb1,gb8} x {vmap,cap16,cap8},
# one chip per process, HEIR prepared + vmap, default VMEM, same flags/env as run_full*.sh.
# r2 = second independent compile of the Original (compile-to-compile variance).
# xcheck = in-process bit-identity of cap16/cap8 vs the Original under one key set.
# 8 workers (one per chip) pull jobs from jobs.txt, longest first.
D=$HOME/multichip-laxmap-20261124; E=$HOME/mac-exp-20261126; M=$E/matrix
cd $M; mkdir -p full logs xprof xcheck
export CROSS_MNIST_DIR=$D/mnist PYTHONUNBUFFERED=1
PY=$HOME/venv_multichip/bin/python

pop() {  # atomically take the first line of jobs.txt
  flock queue.lock sh -c 'l=$(head -1 jobs.txt); [ -n "$l" ] && sed -i 1d jobs.txt; echo "$l"'
}
run_job() {  # chip kind model prog [tag gb rep]
  local chip=$1 kind=$2 m=$3 p=$4 tag=$5 gb=$6 rep=$7 rc
  local env="TPU_VISIBLE_CHIPS=$chip TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1"
  if [ "$kind" = time ]; then
    local out=$m-$tag-gb$gb$rep
    echo "$(date -u +%FT%TZ) chip$chip start $out" >> logs/queue.log
    env $env timeout 28800 $PY -u $D/heir/benchmark_data_parallel.py --model $m \
      --compiled-source $E/programs/${p}_${tag}.py --support-dir $D/support --cross-root $D/cross \
      --device tpu --chip-counts 1 --global-batch $gb --warmups 1 --repeats 5 \
      --xprof-dir $M/xprof/$out --xprof-server-steps 3 --xprof-end-to-end-steps 1 \
      --output-dir $M/full/$out > logs/$out.log 2>&1
    rc=$?; echo "$(date -u +%FT%TZ) chip$chip done $out rc=$rc" >> logs/queue.log
  else
    echo "$(date -u +%FT%TZ) chip$chip start xcheck-$m" >> logs/queue.log
    env $env timeout 28800 $PY -u $M/xcheck.py --model $m --support-dir $D/support \
      --cross-root $D/cross --out $M/xcheck/$m.json --n 2 \
      --variant original=$E/programs/${p}_vmap.py --variant cap16=$E/programs/${p}_cap16.py \
      --variant cap8=$E/programs/${p}_cap8.py > logs/xcheck-$m.log 2>&1
    rc=$?; echo "$(date -u +%FT%TZ) chip$chip done xcheck-$m rc=$rc" >> logs/queue.log
  fi
}
worker() {
  local chip=$1 job
  while job=$(pop) && [ -n "$job" ]; do run_job $chip $job; done
}
echo "$(date -u +%FT%TZ) matrix start" >> logs/queue.log
for c in 0 1 2 3 4 5 6 7; do worker $c & sleep 2; done
wait
echo "$(date -u +%FT%TZ) matrix all done" >> logs/queue.log
