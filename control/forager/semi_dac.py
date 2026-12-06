"""Semi-DAC with PPO on the two-biome Forager experiment.

Semi-DAC follows DAC until a configured environment step, then permanently
freezes every intra-option policy and, optionally, every termination function.
The master policy and option-value critic remain plastic throughout training.
"""

from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple
import math
import os
import pickle
import random
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import wandb

from forager_env import make_forager_env
from ppo import (
	ForagerPolicyBody,
	add_common_arguments,
	clipped_value_loss,
	compute_gae,
	layer_init,
	representation_sample,
	stable_rank_percent,
	validate_common_arguments,
)
from replay import observation_tensor


class DACOutput(NamedTuple):
	master_logits: torch.Tensor
	beta_logits: torch.Tensor
	action_logits: torch.Tensor
	option_values: torch.Tensor
	critic_features: torch.Tensor


class DoubleActorCritic(nn.Module):
	"""Master policy, option policies/terminations, and one option critic."""

	def __init__(
		self, input_dim: int, num_actions: int, num_options: int,
	):
		super().__init__()
		self.num_actions = num_actions
		self.num_options = num_options

		# Each policy/value body exactly matches the PPO body. As in the DAC
		# reference, the master, critic, and every pi_o/beta_o are independent.
		self.master_body = ForagerPolicyBody(input_dim)
		self.critic_body = ForagerPolicyBody(input_dim)
		self.option_bodies = nn.ModuleList(
			ForagerPolicyBody(input_dim) for _ in range(num_options)
		)
		self.termination_bodies = nn.ModuleList(
			ForagerPolicyBody(input_dim) for _ in range(num_options)
		)
		self.master_head = layer_init(nn.Linear(64, num_options), gain=0.01)
		self.critic_head = layer_init(nn.Linear(64, num_options), gain=1.0)
		self.option_heads = nn.ModuleList(
			layer_init(nn.Linear(64, num_actions), gain=0.01)
			for _ in range(num_options)
		)
		self.termination_heads = nn.ModuleList(
			layer_init(nn.Linear(64, 1), gain=0.01)
			for _ in range(num_options)
		)

	def forward(self, observations: torch.Tensor) -> DACOutput:
		master_logits = self.master_head(self.master_body(observations))
		critic_features = self.critic_body(observations)
		option_values = self.critic_head(critic_features)
		action_logits = torch.stack([
			head(body(observations))
			for body, head in zip(self.option_bodies, self.option_heads)
		], dim=1)
		beta_logits = torch.cat([
			head(body(observations))
			for body, head in zip(
				self.termination_bodies, self.termination_heads
			)
		], dim=1)
		return DACOutput(
			master_logits, beta_logits, action_logits,
			option_values, critic_features,
		)

	@staticmethod
	def _selected_branch(
		observations: torch.Tensor,
		options: torch.Tensor,
		bodies: nn.ModuleList,
		heads: nn.ModuleList,
	):
		"""Evaluate only the branch selected by each batch element."""
		if observations.shape[0] == 1:
			option = options.item()
			return heads[option](bodies[option](observations))
		index_chunks = []
		output_chunks = []
		for option, (body, head) in enumerate(zip(bodies, heads)):
			indices = (options == option).nonzero(as_tuple=True)[0]
			if indices.numel():
				index_chunks.append(indices)
				output_chunks.append(head(body(observations.index_select(0, indices))))
		indices = torch.cat(index_chunks)
		outputs = torch.cat(output_chunks)
		return outputs[indices.argsort()]

	def get_option_values(self, observations: torch.Tensor) -> torch.Tensor:
		return self.critic_head(self.critic_body(observations))

	def high_distribution_for(
		self,
		observations: torch.Tensor,
		previous_options: torch.Tensor,
		initial: torch.Tensor,
	):
		master_logits = self.master_head(self.master_body(observations))
		selected_beta_logits = self._selected_branch(
			observations, previous_options,
			self.termination_bodies, self.termination_heads,
		).squeeze(1)
		return self._compose_high_distribution(
			master_logits, selected_beta_logits, previous_options, initial
		)

	def low_distribution_for(
		self, observations: torch.Tensor, options: torch.Tensor,
	):
		logits = self._selected_branch(
			observations, options, self.option_bodies, self.option_heads
		)
		return Categorical(logits=logits)

	def _compose_high_distribution(
		self,
		master_logits: torch.Tensor,
		selected_beta_logits: torch.Tensor,
		previous_options: torch.Tensor,
		initial: torch.Tensor,
	):
		master_probabilities = master_logits.softmax(dim=-1)
		beta = selected_beta_logits.sigmoid().unsqueeze(1)
		continuation = torch.nn.functional.one_hot(
			previous_options, self.num_options
		).to(master_probabilities.dtype)
		probabilities = (
			(1.0 - beta) * continuation + beta * master_probabilities
		)
		probabilities = torch.where(
			initial[:, None], master_probabilities, probabilities
		)
		return Categorical(probs=probabilities), beta.squeeze(1), probabilities

	def high_distribution(
		self,
		output: DACOutput,
		previous_options: torch.Tensor,
		initial: torch.Tensor,
	):
		"""Construct pi^H(o_t | (o_{t-1}, s_t)) exactly from DAC."""
		selected_beta_logits = output.beta_logits.gather(
			1, previous_options[:, None]
		).squeeze(1)
		return self._compose_high_distribution(
			output.master_logits, selected_beta_logits, previous_options, initial
		)

	def low_distribution(
		self, output: DACOutput, options: torch.Tensor,
	):
		batch = torch.arange(options.shape[0], device=options.device)
		return Categorical(logits=output.action_logits[batch, options])

	def optimizer_groups(self, actor_lr: float, critic_lr: float):
		critic_parameters = [
			*self.critic_body.parameters(), *self.critic_head.parameters(),
		]
		critic_ids = {id(parameter) for parameter in critic_parameters}
		actor_parameters = [
			parameter for parameter in self.parameters()
			if id(parameter) not in critic_ids
		]
		return (
			{"params": actor_parameters, "lr": actor_lr},
			{"params": critic_parameters, "lr": critic_lr},
		)


def freeze_option_skills(
	network: DoubleActorCritic,
	optimizer: optim.Optimizer,
	freeze_termination: bool,
) -> int:
	"""Freeze pi_o and optionally beta_o, including their private encoders."""
	modules: list[nn.Module] = [network.option_bodies, network.option_heads]
	if freeze_termination:
		modules.extend((network.termination_bodies, network.termination_heads))
	parameters = [
		parameter
		for module in modules
		for parameter in module.parameters()
	]
	for parameter in parameters:
		parameter.requires_grad_(False)
		parameter.grad = None
		# Removing Adam moments makes the freeze permanent even if optimizer
		# internals change and releases state that will never be used again.
		optimizer.state.pop(parameter, None)
	return sum(parameter.numel() for parameter in parameters)


def optimize_augmented_mdp(
	network: DoubleActorCritic,
	optimizer: optim.Optimizer,
	buffers: dict[str, torch.Tensor],
	args: Namespace,
	mdp: str,
):
	"""Run PPO on either M^H or M^L using the shared rollout."""
	batch_size = buffers["observations"].shape[0]
	statistics = defaultdict(float)
	updates = 0
	# The DAC paper halves PPO's epochs for each augmented MDP so the total
	# number of minibatch updates is identical to hierarchy-free PPO.
	for _ in range(args.update_epochs // 2):
		permutation = np.random.permutation(batch_size)
		for indices in np.array_split(
			permutation, min(args.num_minibatches, batch_size)
		):
			indices = torch.as_tensor(indices, device=buffers["actions"].device)
			observations = buffers["observations"][indices]
			if mdp == "high":
				distribution, _, _ = network.high_distribution_for(
					observations, buffers["previous_options"][indices],
					buffers["initial"][indices],
				)
				new_log_prob = distribution.log_prob(
					buffers["options"][indices]
				)
				entropy = distribution.entropy().mean()
				# The official DAC implementation holds rollout pi^H fixed in
				# V^H = sum_o pi^H(o|o_prev,s) V^L(s,o), so critic loss
				# cannot leak gradients into the master/termination policies.
				new_value = (
					network.get_option_values(observations)
					* buffers["high_probabilities"][indices]
				).sum(dim=-1)
				old_log_prob = buffers["high_log_probs"][indices]
				old_value = buffers["high_values"][indices]
				returns = buffers["high_returns"][indices]
				advantages = buffers["high_advantages"][indices]
				entropy_coefficient = args.ent_coef
			else:
				distribution = network.low_distribution_for(
					observations, buffers["options"][indices]
				)
				new_log_prob = distribution.log_prob(
					buffers["actions"][indices]
				)
				entropy = torch.zeros((), device=indices.device)
				new_value = network.get_option_values(observations).gather(
					1, buffers["options"][indices, None]
				).squeeze(1)
				old_log_prob = buffers["low_log_probs"][indices]
				old_value = buffers["low_values"][indices]
				returns = buffers["low_returns"][indices]
				advantages = buffers["low_advantages"][indices]
				# DAC+PPO regularizes only the high actor's entropy.
				entropy_coefficient = 0.0

			log_ratio = new_log_prob - old_log_prob
			ratio = log_ratio.exp()
			if args.norm_adv:
				advantages = (
					advantages - advantages.mean()
				) / (advantages.std() + 1e-8)
			policy_loss = torch.maximum(
				-advantages * ratio,
				-advantages * ratio.clamp(
					1.0 - args.clip_coef, 1.0 + args.clip_coef
				),
			).mean()
			value_loss = clipped_value_loss(
				new_value, old_value, returns, args.clip_coef, args.clip_vloss
			)
			loss = (
				policy_loss - entropy_coefficient * entropy
				+ args.vf_coef * value_loss
			)

			optimizer.zero_grad(set_to_none=True)
			loss.backward()
			nn.utils.clip_grad_norm_(network.parameters(), args.max_grad_norm)
			optimizer.step()

			with torch.no_grad():
				approx_kl = ((ratio - 1.0) - log_ratio).mean()
				clip_fraction = (
					(ratio - 1.0).abs() > args.clip_coef
				).float().mean()
			statistics[f"loss/{mdp}_policy"] += policy_loss.item()
			statistics[f"loss/{mdp}_value"] += value_loss.item()
			if mdp == "high":
				statistics["loss/high_entropy"] += entropy.item()
			statistics[f"ppo/{mdp}_approx_kl"] += approx_kl.item()
			statistics[f"ppo/{mdp}_clip_fraction"] += clip_fraction.item()
			updates += 1
	return {key: value / updates for key, value in statistics.items()}, updates


@torch.no_grad()
def dac_grid_outputs(
	env, args: Namespace, network: DoubleActorCritic,
	device: torch.device, reference_observation,
):
	"""Evaluate beta, V^L((s,o)), and V^H((o_prev,s)) over the world."""
	core = env._env
	width, height = core._size
	center = args.aperture_size // 2
	scalar_context = np.asarray(reference_observation)[-5:]
	observations = []
	coordinates = []
	for y in range(height):
		for x in range(width):
			idx = x + y * width
			if (
				idx in core._obj_store.idx_to_name
				and core._obj_store.idx_to_name[idx] == "wall"
			):
				continue
			raw = core._get_observation((x, y)).copy()
			raw[center, center] = False
			observation = env._paper_observation(raw, None, 0.0)
			observation[-5:] = scalar_context
			observations.append(observation)
			coordinates.append((x, y))

	was_training = network.training
	network.eval()
	output = network(observation_tensor(np.stack(observations)).to(device))
	if was_training:
		network.train()

	low_values = output.option_values.cpu().numpy()
	termination = output.beta_logits.sigmoid().cpu().numpy()
	master = output.master_logits.softmax(dim=-1)
	high_values = []
	for previous_option in range(args.num_options):
		beta = output.beta_logits[:, previous_option].sigmoid().unsqueeze(1)
		continuation = torch.nn.functional.one_hot(
			torch.full(
				(output.option_values.shape[0],), previous_option,
				device=device,
			),
			args.num_options,
		).to(master.dtype)
		probabilities = (1.0 - beta) * continuation + beta * master
		high_values.append(
			(probabilities * output.option_values).sum(dim=-1).cpu().numpy()
		)

	shape = (args.num_options, height, width)
	low_maps = np.full(shape, np.nan, dtype=np.float32)
	high_maps = np.full(shape, np.nan, dtype=np.float32)
	beta_maps = np.full(shape, np.nan, dtype=np.float32)
	for index, (x, y) in enumerate(coordinates):
		low_maps[:, y, x] = low_values[index]
		beta_maps[:, y, x] = termination[index]
		for previous_option in range(args.num_options):
			high_maps[previous_option, y, x] = high_values[
				previous_option
			][index]
	return low_maps, high_maps, beta_maps


def dac_visualization(
	env, args: Namespace, network: DoubleActorCritic,
	device: torch.device, reference_observation, step: int,
):
	"""Create one compact DAC-specific value/termination diagnostic."""
	os.environ.setdefault(
		"MPLCONFIGDIR",
		str(Path(tempfile.gettempdir()) / "forager_matplotlib_cache"),
	)
	import matplotlib
	matplotlib.use("Agg", force=True)
	import matplotlib.pyplot as plt

	low, high, beta = dac_grid_outputs(
		env, args, network, device, reference_observation
	)
	width, height = env._env._size
	world = env._env.render(mode="world")
	value_min = float(np.nanmin((np.nanmin(low), np.nanmin(high))))
	value_max = float(np.nanmax((np.nanmax(low), np.nanmax(high))))
	if math.isclose(value_min, value_max):
		value_max = value_min + 1e-6

	figure, axes = plt.subplots(
		3, args.num_options,
		figsize=(4.0 * args.num_options, 10.5), dpi=190,
		constrained_layout=True, squeeze=False,
	)
	value_image = None
	beta_image = None
	for option in range(args.num_options):
		for row, values in enumerate((low, high, beta)):
			axis = axes[row, option]
			axis.imshow(
				world, origin="lower", extent=(0, width, 0, height), alpha=0.18
			)
			if row < 2:
				value_image = axis.imshow(
					values[option], origin="lower",
					extent=(0, width, 0, height), cmap="viridis",
					vmin=value_min, vmax=value_max, alpha=0.84,
				)
			else:
				beta_image = axis.imshow(
					values[option], origin="lower",
					extent=(0, width, 0, height), cmap="magma",
					vmin=0.0, vmax=1.0, alpha=0.84,
				)
			axis.set_xlim(0, width)
			axis.set_ylim(0, height)
			axis.set_xticks([])
			axis.set_yticks([])
		axes[0, option].set_title(f"V^L(s, option {option})")
		axes[1, option].set_title(f"V^H(previous option {option}, s)")
		axes[2, option].set_title(f"beta_{option}(s)")
	figure.colorbar(
		value_image, ax=list(axes[:2].reshape(-1)), shrink=0.72,
		label="discounted state value",
	)
	figure.colorbar(
		beta_image, ax=list(axes[2]), shrink=0.72,
		label="termination probability",
	)
	figure.suptitle(
		f"Semi-Double Actor-Critic at step {step:,} | seed={args.seed} | "
		f"task phase={env.task_phase}\n"
		"Position varies; previous-action/reward context is fixed.",
	)
	image = wandb.Image(
		figure, caption=f"Semi-DAC values and terminations at {step:,}"
	)
	plt.close(figure)
	return {
		"double_actor-critic_visualization/value_termination_heatmap": image
	}


def validate_semi_dac_arguments(args: Namespace) -> None:
	validate_common_arguments(args)
	if args.num_options < 2:
		raise ValueError("num-options must be at least 2")
	if args.update_epochs % 2:
		raise ValueError("DAC requires an even update-epochs value")
	if args.option_visualize_interval <= 0:
		raise ValueError("option-visualize-interval must be positive")
	if args.freeze_start < 0:
		raise ValueError("freeze-start must be non-negative")


def train(args: Namespace) -> None:
	validate_semi_dac_arguments(args)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False
	torch.manual_seed(args.seed)
	np.random.seed(args.seed)
	random.seed(args.seed)

	env = make_forager_env(args)
	input_dim = env.observation_space.shape[0]
	network = DoubleActorCritic(
		input_dim, env.action_space.n, args.num_options
	).to(device)
	critic_lr = args.actor_lr * args.critic_lr_scale
	optimizer = optim.Adam(
		network.optimizer_groups(args.actor_lr, critic_lr),
		betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps,
	)

	algorithm_name = "Semi-DAC w/ PPO"
	termination_tag = "frozen" if args.freeze_termination else "plastic"
	filename = (
		f"Semi_DAC_Forager_steps_{args.t_steps}_period_{args.reward_period}"
		f"_fov_{args.aperture_size}_rollout_{args.rollout_steps}"
		f"_options_{args.num_options}_freeze_{args.freeze_start}"
		f"_termination_{termination_tag}_lr_{args.actor_lr}_seed_{args.seed}"
	)
	wandb.init(
		project="Forager_testbed", name=filename, group=algorithm_name,
		mode=args.wandb_mode,
		config={
			**vars(args), "critic_lr": critic_lr,
			"epochs_per_augmented_mdp": args.update_epochs // 2,
			"algorithm": algorithm_name, "environment": env.game_name,
			"option_execution": "DAC high-MDP polling distribution",
			"critic": "single V^L(s, o); V^H=sum_o pi^H V^L",
			"frozen_components": (
				"intra-option policies and terminations"
				if args.freeze_termination else "intra-option policies"
			),
			"stable_rank_definition": "99% singular-value mass, scaled to 100",
		},
	)

	returns_array = np.zeros(args.t_steps, dtype=np.float32)
	return_window_sum = 0.0
	global_step = 0
	gradient_updates = 0
	next_log_step = args.log_frequency
	next_rank_step = args.stable_rank_frequency
	next_visual_step = args.option_visualize_interval
	rank_rng = np.random.default_rng(args.seed + 900_001)
	state = observation_tensor(env.reset()).to(device)
	next_done = torch.zeros((), device=device)
	previous_option = torch.zeros((), dtype=torch.long, device=device)
	initial = torch.ones((), dtype=torch.bool, device=device)
	info = {"task_phase": env.task_phase}
	option_counts = np.zeros(args.num_options, dtype=np.int64)
	option_changes = 0
	noninitial_decisions = 0
	beta_sum = 0.0
	option_skills_frozen = False

	while global_step < args.t_steps:
		# freeze_start=0 freezes before the first environment interaction.
		if not option_skills_frozen and global_step >= args.freeze_start:
			freeze_option_skills(
				network, optimizer, args.freeze_termination
			)
			option_skills_frozen = True
		rollout_length = min(args.rollout_steps, args.t_steps - global_step)
		if not option_skills_frozen:
			# End exactly at the freeze boundary. The collected pre-freeze data
			# receives one final update before pi_o/beta_o become immutable.
			rollout_length = min(
				rollout_length, args.freeze_start - global_step
			)
		buffers = {
			"observations": torch.empty(
				(rollout_length, input_dim), device=device
			),
			"previous_options": torch.empty(
				rollout_length, dtype=torch.long, device=device
			),
			"options": torch.empty(
				rollout_length, dtype=torch.long, device=device
			),
			"actions": torch.empty(
				rollout_length, dtype=torch.long, device=device
			),
			"initial": torch.empty(
				rollout_length, dtype=torch.bool, device=device
			),
			"high_probabilities": torch.empty(
				(rollout_length, args.num_options), device=device
			),
			"high_log_probs": torch.empty(rollout_length, device=device),
			"low_log_probs": torch.empty(rollout_length, device=device),
			"high_values": torch.empty(rollout_length, device=device),
			"low_values": torch.empty(rollout_length, device=device),
			"rewards": torch.empty(rollout_length, device=device),
			"dones": torch.empty(rollout_length, device=device),
		}

		for rollout_step in range(rollout_length):
			buffers["observations"][rollout_step].copy_(state)
			buffers["previous_options"][rollout_step] = previous_option
			buffers["initial"][rollout_step] = initial
			buffers["dones"][rollout_step] = next_done
			with torch.no_grad():
				state_batch = state.unsqueeze(0)
				high_dist, selected_beta, high_probabilities = (
					network.high_distribution_for(
						state_batch, previous_option.view(1), initial.view(1)
					)
				)
				option = high_dist.sample()
				low_dist = network.low_distribution_for(state_batch, option)
				action = low_dist.sample()
				option_values = network.get_option_values(state_batch)
				low_value = option_values.gather(
					1, option[:, None]
				).squeeze(1)
				high_value = (
					option_values * high_probabilities
				).sum(dim=-1)
			buffers["options"][rollout_step] = option.squeeze(0)
			buffers["actions"][rollout_step] = action.squeeze(0)
			buffers["high_probabilities"][rollout_step] = (
				high_probabilities.squeeze(0)
			)
			buffers["high_log_probs"][rollout_step] = (
				high_dist.log_prob(option).squeeze(0)
			)
			buffers["low_log_probs"][rollout_step] = (
				low_dist.log_prob(action).squeeze(0)
			)
			buffers["high_values"][rollout_step] = high_value.squeeze(0)
			buffers["low_values"][rollout_step] = low_value.squeeze(0)

			option_index = option.item()
			option_counts[option_index] += 1
			if not initial.item():
				noninitial_decisions += 1
				option_changes += int(option_index != previous_option.item())
				beta_sum += selected_beta.item()

			next_state, reward, done, info = env.step(action.item())
			buffers["rewards"][rollout_step] = reward
			returns_array[global_step] = reward
			return_window_sum += reward
			if global_step >= args.return_smoothing_window:
				return_window_sum -= returns_array[
					global_step - args.return_smoothing_window
				]
			global_step += 1
			state = observation_tensor(
				env.reset() if done else next_state
			).to(device)
			next_done = torch.tensor(float(done), device=device)
			previous_option = option.squeeze(0)
			initial = torch.tensor(bool(done), device=device)

		with torch.no_grad():
			state_batch = state.unsqueeze(0)
			high_dist, _, high_probabilities = network.high_distribution_for(
				state_batch, previous_option.view(1), initial.view(1)
			)
			next_option = high_dist.sample()
			option_values = network.get_option_values(state_batch)
			next_low_value = option_values.gather(
				1, next_option[:, None]
			).squeeze()
			next_high_value = (
				option_values * high_probabilities
			).sum()
			low_advantages, low_returns = compute_gae(
				buffers["rewards"], buffers["low_values"], buffers["dones"],
				next_low_value, next_done, args.gamma, args.gae_lambda,
			)
			high_advantages, high_returns = compute_gae(
				buffers["rewards"], buffers["high_values"], buffers["dones"],
				next_high_value, next_done, args.gamma, args.gae_lambda,
			)
		buffers.update({
			"low_advantages": low_advantages,
			"low_returns": low_returns,
			"high_advantages": high_advantages,
			"high_returns": high_returns,
		})

		training_metrics = {}
		mdps = ["high", "low"]
		random.shuffle(mdps)
		for mdp in mdps:
			metrics, update_count = optimize_augmented_mdp(
				network, optimizer, buffers, args, mdp
			)
			training_metrics.update(metrics)
			gradient_updates += update_count
		if not option_skills_frozen and global_step >= args.freeze_start:
			freeze_option_skills(
				network, optimizer, args.freeze_termination
			)
			option_skills_frozen = True

		log_training = global_step >= next_log_step or global_step == args.t_steps
		log_rank = global_step >= next_rank_step or global_step == args.t_steps
		visualize = (
			args.wandb_mode != "disabled"
			and (
				global_step >= next_visual_step
				or global_step == args.t_steps
			)
		)
		if log_training or log_rank or visualize:
			metrics = {}
			if log_training:
				window_size = min(global_step, args.return_smoothing_window)
				metrics.update(training_metrics)
				metrics.update({
					"average_reward": return_window_sum / window_size,
					"environment/task_phase": info["task_phase"],
					"gradient_updates": gradient_updates,
					"semi_dac/options_frozen": float(option_skills_frozen),
					"double_actor-critic_behavior/option_change_rate": (
						option_changes / max(noninitial_decisions, 1)
					),
					"double_actor-critic_termination/mean_probability": (
						beta_sum / max(noninitial_decisions, 1)
					),
				})
				for option_index in range(args.num_options):
					metrics[
						f"double_actor-critic_behavior/occupancy_option_{option_index}"
					] = option_counts[option_index] / global_step
				while next_log_step <= global_step:
					next_log_step += args.log_frequency
			if log_rank:
				with torch.no_grad():
					sample = representation_sample(
						buffers["observations"], args.stable_rank_samples, rank_rng
					)
					features = network.critic_body(sample)
				metrics["plasticity/stable_rank"] = stable_rank_percent(features)
				while next_rank_step <= global_step:
					next_rank_step += args.stable_rank_frequency
			if visualize:
				metrics.update(dac_visualization(
					env, args, network, device, state.detach().cpu().numpy(),
					global_step,
				))
				while next_visual_step <= global_step:
					next_visual_step += args.option_visualize_interval
			wandb.log(metrics, step=global_step)

	if args.save_model:
		Path("models").mkdir(exist_ok=True)
		torch.save(network.state_dict(), Path("models") / f"{filename}_agent.pt")
	if args.plot:
		import matplotlib.pyplot as plt
		plt.plot(returns_array)
		plt.show()
	if args.save:
		Path("results").mkdir(exist_ok=True)
		with (Path("results") / f"{filename}_returns.pkl").open("wb") as file:
			pickle.dump(returns_array, file)
	env.close()
	wandb.finish()


def parse_args() -> Namespace:
	parser = ArgumentParser(
		description="Semi-DAC with frozen options on the Figure 5 Forager task"
	)
	add_common_arguments(parser)
	parser.add_argument("--num-options", type=int, default=4)
	parser.add_argument(
		"--freeze-start", type=int, default=1_000_000,
		help=(
			"environment step after which pi_o is frozen; the default spans "
			"two complete 500k-step reward periods"
		),
	)
	parser.add_argument(
		"--freeze-termination", action=BooleanOptionalAction, default=True,
		help="freeze beta_o together with pi_o (default: true)",
	)
	parser.add_argument(
		"--option-visualize-interval", "--option_visualize_interval",
		dest="option_visualize_interval", type=int, default=1_000_000,
	)
	return parser.parse_args()


if __name__ == "__main__":
	train(parse_args())
