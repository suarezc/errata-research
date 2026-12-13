#!/bin/bash
# fresh.sh NAME TASK SEED EACH PARTS "ENV=..": one LIBERO-Spatial task on starts LIBERO draws, PARTS runs side by side of EACH
# episodes each; episode k of the whole has seed SEED+k, and a start with the plate under y = 0.18 m is drawn again.
# A process's first seed also seeds the policy's sampling noise, so two runs are comparable only with the same split.
name=$1; task=$2; seed=$3; each=$4; parts=$5; envs=$6; d=$(dirname $0); runs=${RUNS:-runs}
for ((i = 0; i < parts; i++)); do
  TASKS="[$task]" EPISODES=$each $d/run.sh $name-$i ${THREADS:-2} "$envs VLA_FRESH=0.18" --seed=$((seed + i * each)) --env.init_states=false > /dev/null &
done
wait
cat $runs/$name-*.world.jsonl > $runs/$name.world.jsonl
python3 $d/paired.py count $runs/$name.world.jsonl
