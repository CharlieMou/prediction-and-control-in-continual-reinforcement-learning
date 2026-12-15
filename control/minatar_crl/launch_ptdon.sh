#!/usr/bin/env bash
# Usage: ./launch_ptdon.sh [gpu=0]

set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

seeds=(32 48)
gpu="${1:-1}"
t_steps=$(python -c 'from CL_envs_fixed import NUM_TASK_STAGES; print(NUM_TASK_STAGES * 1_000_000)')
switch_steps=1000000
batch_size=64

mkdir -p logs

pids=()
labels=()
for seed in "${seeds[@]}"; do
	label="PT_DON_seed_${seed}_gpu_${gpu}"
	echo "Launching pt_don.py, seed=${seed}, GPU=${gpu}"
	CUDA_VISIBLE_DEVICES="$gpu" python pt_don.py \
		--env-name all \
		--seed "$seed" \
		--t-steps "$t_steps" \
		--switch "$switch_steps" \
		--batch-size "$batch_size" \
		--num-options 2 \
		--max-option-steps 15 \
		--random-termination-prob 0.01 \
		--lr1 1e-7 \
		--lr2 1e-4 \
		--update 50000 \
		--decay 0.9 \
		--visualization-frequency 500000 \
		--visualization-steps 250 \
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
