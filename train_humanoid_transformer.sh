#!/bin/bash

if [ $# -ne 2 ]; then
  echo "1. Algorithm? [tdipo, dtdiffpg] 2. AdaLN? [true, false]"
  exit 1
fi

env=humanoid
envName=Humanoid-v4

path=outputs/ais
algo="$1"
adaln="$2"
adaln=$(echo "$adaln" | tr '[:upper:]' '[:lower:]')
while [[ $adaln != "true" ]] && [[ $adaln != "false" ]]; do
    read -rp "Use AdaLN? [true, false] " adaln
    adaln=$(echo "$adaln" | tr '[:upper:]' '[:lower:]')
done

gptInit="true"
if [[ $adaln == "true" ]]; then
  gptInit="false"
fi

seeds=(42 1337 25519 50000 60000 448 1743 25925 70000 80000 100000 110000 90000)
iters=(1 2 3)

continue="f"; echo "Will train using seeds:"
for s in "${iters[@]}"; do echo "$s: ${seeds[s-1]}"; done
while [[ $continue != "n" ]] && [[ $continue != "y" ]]; do
    read -rp "Continue? (y/n) " continue
done
if [[ $continue == "n" ]]; then exit 0; fi

export DEBUG=0
user=$(whoami)
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/$user/.mujoco/mujoco210/bin

for iter in "${iters[@]}"; do
  if [[ $adaln == "true" ]]; then
    iterPath=adaln_"$iter"
  else
    iterPath=xattn_"$iter"
  fi
  iterPath=targethor1_"$iterPath"

  ret=1
  while [ $ret -ne 0 ]; do
    python scripts/train_ais.py hydra.run.dir="$path"/"$env"/"$algo"/"$iterPath"/ algo="$algo"_algo env.name="$envName" use_obs_history="true" algo.adaptive_layer_norm="$adaln" algo.gpt_encoder.use_gpt_init="$gptInit" algo.gpt_decoder.use_gpt_init="$gptInit" seed=${seeds[iter-1]} algo.cri_class=DoubleQ algo.update_times=16 algo.target_horizon_len=1 algo.horizon_len=8 observation_history_len=5
    ret=$?
    if [ $ret -ne 0 ]; then
      echo "Failed to run iter $iter (exit code: $ret) ! Retrying in 3 seconds ..."
      sleep 3
    fi
  done
done
