#!/bin/bash

if [ $# -ne 2 ]; then
  echo "1. Algorithm? [sac, td3, dipo, ddiffpg, diffq, consistac, tdipo, dtdiffpg] 2. Use history? [true, false]"
  exit 1
fi

env=panda_drawer
envName=PandaDrawerMulti

path=outputs/icra
algo="$1"
history="$2"
history=$(echo "$history" | tr '[:upper:]' '[:lower:]')
while [[ $history != "true" ]] && [[ $history != "false" ]]; do
    read -rp "Use history? [true, false] " history
    history=$(echo "$history" | tr '[:upper:]' '[:lower:]')
done

seeds=(42 1337 25519 50000 60000 448 1743 25925 70000 80000 100000 110000 90000)
iters=(1 2 3 4 5 6 7 8 9 10 11 12 13)

continue="f"; echo "Will train using seeds:"
for s in "${iters[@]}"; do echo "$s: ${seeds[s-1]}"; done
while [[ $continue != "n" ]] && [[ $continue != "y" ]]; do
    read -rp "Continue? (y/n) " continue
done
if [[ $continue == "n" ]]; then exit 0; fi

export DEBUG=0
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/ubuntu/.mujoco/mujoco210/bin

for iter in "${iters[@]}"; do
  if [[ $history == "true" ]]; then
    iterPath=hist_"$iter"
  else
    iterPath="$iter"
  fi
  python scripts/train_icra_poster.py hydra.run.dir="$path"/"$env"/"$algo"/"$iterPath"/ algo="$algo"_algo env.name="$envName" use_obs_history="$history" algo.cri_class=DoubleQ seed=${seeds[iter-1]} || { echo "Failed to run iter: $iter !"; exit 1; }
done
