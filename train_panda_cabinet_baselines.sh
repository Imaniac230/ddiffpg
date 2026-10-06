#!/bin/bash

if [ $# -ne 2 ]; then
  echo "1. Algorithm? [sac, td3, dipo, ddiffpg, diffq, consistac] 2. Use history? [true, false]"
  exit 1
fi

env=panda_cabinet
envName=PandaCabinet

path=outputs/ais
algo="$1"
history="$2"
history=$(echo "$history" | tr '[:upper:]' '[:lower:]')
while [[ $history != "true" ]] && [[ $history != "false" ]]; do
    read -rp "Use history? [true, false] " history
    history=$(echo "$history" | tr '[:upper:]' '[:lower:]')
done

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

if [[ $algo == "ddiffpg" ]]; then
  script=ddiffpg
else
  script=baselines
fi

for iter in "${iters[@]}"; do
  if [[ $history == "true" ]]; then
    iterPath=hist_"$iter"
  else
    iterPath="$iter"
  fi

  ret=1
  while [ $ret -ne 0 ]; do
    python scripts/"$script"_main.py hydra.run.dir="$path"/"$env"/"$algo"/"$iterPath"/ algo="$algo"_algo env.name="$envName" use_obs_history="$history" seed=${seeds[iter-1]} algo.update_times=16
    ret=$?
    if [ $ret -ne 0 ]; then
      echo "Failed to run iter $iter (exit code: $ret) ! Retrying in 3 seconds ..."
      sleep 3
    fi
  done
done
