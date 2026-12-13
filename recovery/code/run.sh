#!/bin/bash
# run.sh NAME THREADS "ENV=.. ENV=.." [extra lerobot-eval arguments]: one evaluation process over LIBERO-Spatial tasks.
# The evaluation's own output goes to $RUNS/NAME, the episode log to $RUNS/NAME.world.jsonl and what the process printed
# to $RUNS/NAME.log. RUNS defaults to ./runs. POLICY is a checkpoint folder; unset, the public lerobot/smolvla_libero.
# LEROBOT_PYTHON is the Python of an environment with LeRobot; LIBERO_HOME is a folder whose .venv has LIBERO.
name=$1; threads=$2; envs=$3; shift 3
here="$(cd "$(dirname "$0")" && pwd)"; runs=${RUNS:-runs}
out=$runs/$name
suite=${SUITE:-libero_spatial}; tasks=${TASKS:-[0,1,2,3,4,5,6,7,8,9]}; episodes=${EPISODES:-2}
rm -rf $out; mkdir -p $runs
wlog=$runs/$name.world.jsonl; rm -f $wlog
start=$(date +%s)
env $envs PROBE_PATCH=disturb:install,reflex:install VLA_WORLD_LOG=$wlog OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads \
  ${LEROBOT_PYTHON:-python} $here/libero_run.py \
  --policy.path=${POLICY:-lerobot/smolvla_libero} --policy.device=cpu --policy.load_vlm_weights=false \
  --env.type=libero --env.task=$suite --env.task_ids="$tasks" --eval.n_episodes=$episodes --eval.batch_size=1 \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --output_dir=$out "$@" > $runs/$name.log 2>&1
echo "$name exit $? seconds $(( $(date +%s) - start ))"
