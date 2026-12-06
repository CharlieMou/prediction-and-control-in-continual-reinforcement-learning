#!/usr/bin/env bash

set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

gpu=2
seeds=(18 34 50)
t_steps=10000000
freeze_start=500000

mkdir -p logs

pids=()
labels=()
for seed in "${seeds[@]}"; do
	label="Semi_DAC_seed_${seed}_freeze_${freeze_start}_gpu_${gpu}"
	echo "Launching semi_dac.py, seed=${seed}, freeze=${freeze_start}, GPU=${gpu}"
	CUDA_VISIBLE_DEVICES="$gpu" python semi_dac.py \
		--seed "$seed" \
		--t-steps "$t_steps" \
		--aperture-size 9 \
		--reward-period 500000 \
		--actor-lr 3e-4 \
		--critic-lr-scale 0.1 \
		--rollout-steps 2048 \
		--update-epochs 4 \
		--num-minibatches 32 \
		--ent-coef 0.01 \
		--num-options 2 \
		--freeze-start "$freeze_start" \
		--freeze-termination \
		--save >"logs/${label}.log" 2>&1 &
	pids+=("$!")
	labels+=("$label")
done

status=0
for index in "${!pids[@]}"; do
	if wait "${pids[$index]}"; then
		echo "Finished: ${labels[$index]}"
	else
		echo "Failed: ${labels[$index]} (see logs/${labels[$index]}.log)" >&2
		status=1
	fi
done

exit "$status"
