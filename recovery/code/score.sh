#!/bin/bash
# score.sh NAME [DISTURBANCE]: a policy on the 40 disturbed scoring starts (seeds 200000..200039, four processes of ten) and the
# 20 undisturbed ones (200040..200059, two processes of ten), with nothing helping it. NAME is a checkpoint $WORK/ckpt-NAME
# that train.sh made, or `stock` for the public checkpoint. DISTURBANCE is drop (the default) or drop:0.04, the bowl
# returned 4 cm from where it started. Logs: $RUNS/sc-NAME-d.world.jsonl and $RUNS/sc-NAME-u.world.jsonl.
N=$1; d=$(dirname $0)
[ "$N" = stock ] || export POLICY=${WORK:-work}/ckpt-$N/pretrained_model
$d/fresh.sh sc-$N-d 2 200000 10 4 "VLA_WORLD=${2:-drop}" &
$d/fresh.sh sc-$N-u 2 200040 10 2 "VLA_WORLD=watch" &
wait
