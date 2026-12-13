#!/bin/bash
# train.sh NAME "RECORDED DIRS" "HEALED.PY OPTIONS" ["EXTRA TRAINER ARGUMENTS"]: build the dataset $WORK/ds-NAME from recorded
# episodes and fine-tune the public checkpoint on it by the experiment's fixed recipe: 1,000 steps, batch 64, learning rate
# 5e-5, the action expert only. The checkpoint is $WORK/ckpt-NAME/pretrained_model; one line of JSON about the set is in
# $WORK/ds-NAME.json. Needs a GPU and lerobot[smolvla]==0.4.4 (lerobot-train on the PATH); a run took about 17 minutes on one L40S.
#
#   train.sh D100  "work/calm work/resc"   "--plain 25 --rescues 100"
#   train.sh D50   "work/calm work/resc"   "--plain 25 --rescues 50 --repeat 2"
#   train.sh D25   "work/calm work/resc"   "--plain 25 --rescues 25 --repeat 4"
#   train.sh D10   "work/calm work/resc"   "--plain 25 --rescues 10 --repeat 10"
#   train.sh D100b "work/calm work/resc"   "--plain 25 --rescues 100" "--seed=2000"
#   train.sh D100m "work/calm work/resc-m" "--plain 25 --rescues 100"
#   train.sh C     "work/calm"             "--plain 25"
#   train.sh E     "work/calm"             ""
set -e -o pipefail
N=$1; here="$(cd "$(dirname "$0")" && pwd)"; R=${WORK:-work}
rm -rf $R/ds-$N $R/train-$N $R/ckpt-$N; mkdir -p $R/ckpt-$N
${LEROBOT_PYTHON:-python} $here/healed.py $2 $R/ds-$N $3 2>&1 | tail -1 | tee $R/ds-$N.json
lerobot-train --policy.path=lerobot/smolvla_libero --policy.load_vlm_weights=false --policy.push_to_hub=false --policy.device=cuda \
  --dataset.repo_id=errata/rx-$N --dataset.root=$R/ds-$N --dataset.video_backend=pyav --dataset.image_transforms.enable=true \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --batch_size=64 --steps=1000 --save_freq=500 --log_freq=50 --num_workers=8 --wandb.enable=false --output_dir=$R/train-$N \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=true --policy.optimizer_lr=5e-5 $4
cp -r $R/train-$N/checkpoints/001000/pretrained_model $R/ckpt-$N/
ls $R/ckpt-$N/pretrained_model/model.safetensors
