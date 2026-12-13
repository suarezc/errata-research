#!/bin/bash
# suite.sh NAME ["ENV=.."]: a policy on the standard protocol, LIBERO-Spatial's ten tasks with ten stored starts each, in five
# processes of two tasks. NAME is a checkpoint $WORK/ckpt-NAME that train.sh made, or `stock` for the public checkpoint.
# Log: $RUNS/std-NAME.world.jsonl. SUITE=libero_object runs LIBERO-Object the same way.
N=$1; d=$(dirname $0); runs=${RUNS:-runs}
[ "$N" = stock ] || export POLICY=${WORK:-work}/ckpt-$N/pretrained_model
for i in 0 1 2 3 4; do TASKS="[$((2*i)),$((2*i+1))]" EPISODES=10 $d/run.sh std-$N-$i 2 "VLA_WORLD=watch $2" > /dev/null & done
wait
cat $runs/std-$N-?.world.jsonl > $runs/std-$N.world.jsonl
python3 $d/paired.py count $runs/std-$N.world.jsonl
