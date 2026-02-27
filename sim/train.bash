#!/usr/bin/env bash
set -euo pipefail

# task list
# tasks=(
#   dexart_bucket
#   dexart_faucet
#   dexart_laptop
#   dexart_toilet
#   # add task names
# )

# tasks=(
#   adroit_door
#   adroit_hammer
#   adroit_pen
# )

# tasks=(
#   dexart_bucket
#   dexart_faucet
#   dexart_laptop
#   dexart_toilet
# )

# metaworld
# tasks=(
#   metaworld_assembly
#   metaworld_basketball
#   metaworld_bin-picking
#   metaworld_box-close
#   metaworld_button-press-topdown-wall
#   metaworld_button-press-topdown
#   metaworld_button-press-wall
#   metaworld_button-press
#   metaworld_coffee-button
#   metaworld_coffee-pull
#   metaworld_coffee-push
#   metaworld_dial-turn
#   metaworld_disassemble
#   metaworld_door-close
#   metaworld_door-lock
#   metaworld_door-open
#   metaworld_door-unlock
#   metaworld_drawer-close
#   metaworld_drawer-open
#   metaworld_faucet-close
#   metaworld_faucet-open
#   metaworld_hammer
#   metaworld_hand-insert
#   metaworld_handle-press
#   metaworld_handle-pull-side
#   metaworld_handle-pull
#   metaworld_lever-pull
#   metaworld_peg-insert-side
#   metaworld_peg-unplug-side
#   metaworld_pick-out-of-hole
#   metaworld_pick-place-wall
#   metaworld_pick-place
#   metaworld_plate-slide-back-side
#   metaworld_plate-slide-back
#   metaworld_plate-slide-side
#   metaworld_plate-slide
#   metaworld_push-wall
#   metaworld_push
#   metaworld_reach-wall
#   metaworld_reach
#   metaworld_shelf-place
#   metaworld_soccer
#   metaworld_stick-pull
#   metaworld_stick-push
#   metaworld_sweep-into
#   metaworld_sweep
#   metaworld_window-close
#   metaworld_window-open
# )

# tasks=(
#   bidex_over
# )


# tasks=(
#   dexart_bucket
#   dexart_faucet
#   dexart_laptop
#   dexart_toilet
# )

tasks=(
  # dexart_bucket
  # dexart_faucet
  dexart_laptop
  dexart_toilet
  adroit_door
  # adroit_hammer
  adroit_pen
)



# additional info
# info="v4.3.0-vanila-meanflow"
# info="v3.6.3-dptv2-horizon-128"
info="v0.0.5-com_fm-com_cond128_crossattn"
# gpu ids
gpu_device_ids=(0 1 2 3)
# gpu_device_ids=(0 1 2 3 4)
# alg_name="meanflow"
alg_name="fm_com_manifold"

num_tasks=${#tasks[@]}
num_gpus=${#gpu_device_ids[@]}


# copy template
timestamp=$(date +%Y%m%d%H%M%S)
temp_script="scripts/temp/train_policy_temp_${timestamp}.sh"

if [ -f "scripts/train_policy.sh" ]; then
  cp "scripts/train_policy.sh" "$temp_script"
  echo "created copy : $temp_script"
else
  echo "ERROR: scripts/train_policy.sh not found"
  exit 1
fi

# === Start clash proxy in background ===
(
  cd /aiarena/gpfs/tools || exit 1
  ./clash-linux-amd64 -d . &
)
# Give clash a moment to start (optional)
sleep 0.1

echo "total tasks ${num_tasks}, total gpus ${num_gpus}, polling allocation"

# start thread for every gpu
for gpu_idx in "${!gpu_device_ids[@]}"; do
  gpu_id=${gpu_device_ids[gpu_idx]}
  (
    # Export proxy variables for this subprocess
    export http_proxy="http://127.0.0.1:7890"
    export https_proxy="http://127.0.0.1:7890"

    echo "[GPU ${gpu_id}] subprocess started, task indexing"
    for (( i = gpu_idx; i < num_tasks; i += num_gpus )); do
      task=${tasks[i]}
      echo "[GPU ${gpu_id}] exec task: #$i → ${task}"
      # bash scripts/train_policy.sh "${alg_name}" "${task}" "${info}" 0 "${gpu_id}"
      bash "$temp_script" "${alg_name}" "${task}" "${info}" 0 "${gpu_id}"
    done
    echo "[GPU ${gpu_id}] tasks are done"
  ) &
done

wait
echo "all tasks done"
