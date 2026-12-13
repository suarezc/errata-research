#!/bin/bash
# collect.sh [PROGRAM.py]: gather the episodes a fine-tune is made from, on task 2 with the stock policy, six processes each.
# Rescues: the bowl is put back as it is lifted, and when the watcher fires a rescue program takes the arm after a seeded
# delay of 0 to 30 steps and finishes the task; episodes that succeed are kept in $WORK/resc. With no argument the program is
# the tuned one in disturb.py (seeds 100000 and up); with a file, such as rescue_one_shot.py, the one in that file (seeds
# 140000 and up, kept in $WORK/resc-m). Undisturbed episodes of the stock policy are kept in $WORK/calm (seeds 105000 and up).
d=$(dirname $0); work=${WORK:-work}; mkdir -p $work
if [ -n "$1" ]; then
  $d/fresh.sh s2m-resc 2 140000 19 6 "VLA_WORLD=drop VLA_WATCH=0.003 VLA_TEACH=$1 VLA_TEACH_DELAY=30 VLA_RECORD=$work/resc-m"
else
  $d/fresh.sh s2-resc 2 100000 19 6 "VLA_WORLD=drop VLA_WATCH=0.003 VLA_TEACH=1 VLA_TEACH_DELAY=30 VLA_RECORD=$work/resc"
  $d/fresh.sh s2-calm 2 105000 35 6 "VLA_WORLD=watch VLA_RECORD=$work/calm"
fi
