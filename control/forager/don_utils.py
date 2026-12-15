"""Shared deep-option-network components for the two-biome Forager agents."""

from collections import deque
from pathlib import Path
from typing import NamedTuple
import math
import os
import random
import tempfile

import numpy as np
import torch
import torch.nn as nn

from model import CNN
from replay import observation_tensor


class DeepOptionOutput(NamedTuple):
	"""Learned option values and option-conditioned primitive action values."""

	option_values: torch.Tensor
	intra_option_values: torch.Tensor


class DeepOptionNetwork(nn.Module):
	"""DQN encoder with Q_Omega and one Q_o action head per option."""

	def __init__(self, input_dim, num_actions, num_options):
		super().__init__()
		self.num_actions = num_actions
		self.num_options = num_options

		# Reusing CNN and replacing only its output preserves DQN's two
		# 64-unit LayerNorm/ReLU hidden layers and their initialization.
		self.encoder = CNN(input_dim, num_actions)
		feature_dim = self.encoder.fc2.out_features
		self.encoder.output = nn.Identity()
		self.option_values = nn.Linear(feature_dim, num_options)
		self.intra_option_values = nn.Linear(
			feature_dim, num_options * num_actions
		)
		self._initialize_heads(feature_dim)

	def _initialize_heads(self, feature_dim):
		for head in (self.option_values, self.intra_option_values):
			nn.init.trunc_normal_(head.weight, std=1.0 / math.sqrt(feature_dim))
			nn.init.zeros_(head.bias)

	def forward(self, inputs):
		features = self.encoder(inputs)
		return DeepOptionOutput(
			option_values=self.option_values(features),
			intra_option_values=self.intra_option_values(features).reshape(
				-1, self.num_options, self.num_actions
			),
		)


class IntraOptionReplay:
	"""Primitive transitions tagged with their behavior option and beta."""

	def __init__(self, batch_size, device, max_size=1000):
		self.memory = deque(maxlen=max_size)
		self.batch_size = batch_size
		self.device = device

	def store(self, obs, option, action, next_obs, reward, done, beta):
		self.memory.append((
			observation_tensor(obs),
			torch.tensor([option], dtype=torch.int64),
			torch.tensor([action], dtype=torch.int64),
			observation_tensor(next_obs),
			torch.tensor([reward], dtype=torch.float32),
			torch.tensor([float(done)], dtype=torch.float32),
			torch.tensor([beta], dtype=torch.float32),
		))

	def sample(self):
		batch = random.sample(self.memory, min(len(self.memory), self.batch_size))
		fields = map(torch.stack, zip(*batch))
		return tuple(field.to(self.device) for field in fields)

	def size(self):
		return len(self.memory)


def termination_probability(reward, option_steps, max_option_steps, random_beta):
	"""The shared beta specified for every option."""
	if reward != 0.0 or option_steps >= max_option_steps:
		return 1.0
	return random_beta


@torch.no_grad()
def option_grid_outputs(env, args, net, device, reference_observation):
	"""Evaluate Q_Omega and every greedy intra-option policy over the world."""
	core = env._env
	width, height = core._size
	center = args.aperture_size // 2
	scalar_context = np.asarray(reference_observation)[-5:]
	observations = []
	coordinates = []
	valid = np.ones((height, width), dtype=np.bool_)

	for y in range(height):
		for x in range(width):
			idx = x + y * width
			if (
				idx in core._obj_store.idx_to_name
				and core._obj_store.idx_to_name[idx] == "wall"
			):
				valid[y, x] = False
				continue

			raw = core._get_observation((x, y)).copy()
			# Collection occurs before the successor observation is returned.
			raw[center, center] = False
			observation = env._paper_observation(raw, None, 0.0)
			# Vary position only, retaining the current action/reward context.
			observation[-5:] = scalar_context
			observations.append(observation)
			coordinates.append((x, y))

	was_training = net.training
	net.eval()
	output = net(observation_tensor(np.stack(observations)).to(device))
	if was_training:
		net.train()

	policy_maps = np.full(
		(args.num_options, height, width), -1, dtype=np.int64
	)
	value_maps = np.full(
		(args.num_options, height, width), np.nan, dtype=np.float32
	)
	actions = output.intra_option_values.argmax(dim=2).cpu().numpy()
	values = output.option_values.cpu().numpy()
	for index, (x, y) in enumerate(coordinates):
		policy_maps[:, y, x] = actions[index]
		value_maps[:, y, x] = values[index]
	return valid, policy_maps, value_maps


def option_visualization(
	env,
	args,
	net,
	device,
	reference_observation,
	step,
	*,
	value_key="option_visualization/option_value_heatmap",
	policy_key="option_visualization/intra_option_greedy_policy",
	value_title="Q_Omega(s, option {option})",
	policy_title="Option {option}: greedy Q_o(s, a)",
	value_label="option value",
):
	"""Build separate W&B images for option values and intra-option policies."""
	os.environ.setdefault(
		"MPLCONFIGDIR",
		str(Path(tempfile.gettempdir()) / "forager_matplotlib_cache"),
	)
	import matplotlib
	matplotlib.use("Agg", force=True)
	import matplotlib.pyplot as plt
	import wandb

	valid, policies, option_values = option_grid_outputs(
		env, args, net, device, reference_observation
	)
	width, height = env._env._size
	world = env._env.render(mode="world")
	y_grid, x_grid = np.mgrid[0:height, 0:width]
	action_vectors = ((0.0, 0.34), (0.34, 0.0), (0.0, -0.34), (-0.34, 0.0))
	# The requested two-option rendering is red versus blue. Extra options use
	# distinct colorblind-friendly colors while preserving that first pair.
	option_colors = (
		"#D62728", "#1F77B4", "#009E73", "#CC79A7",
		"#E69F00", "#56B4E9", "#000000",
	)

	value_min = float(np.nanmin(option_values))
	value_max = float(np.nanmax(option_values))
	if math.isclose(value_min, value_max):
		value_max = value_min + 1e-6
	value_figure, value_axes = plt.subplots(
		1, args.num_options,
		figsize=(4.3 * args.num_options, 4.8),
		dpi=220, constrained_layout=True, squeeze=False,
	)
	for option, axis in enumerate(value_axes[0]):
		axis.imshow(
			world, origin="lower", extent=(0, width, 0, height), alpha=0.18
		)
		value_image = axis.imshow(
			option_values[option], origin="lower", extent=(0, width, 0, height),
			cmap="viridis", vmin=value_min, vmax=value_max, alpha=0.84,
		)
		axis.set_title(value_title.format(option=option))
		axis.set_xlim(0, width)
		axis.set_ylim(0, height)
		axis.set_xticks([])
		axis.set_yticks([])
	value_figure.colorbar(
		value_image, ax=list(value_axes[0]), shrink=0.80, label=value_label
	)
	value_figure.suptitle(
		f"Option values at step {step:,} | seed={args.seed} | "
		f"task phase={env.task_phase}\n"
		"Position varies; previous-action/reward context is fixed.",
	)
	value_wandb_image = wandb.Image(
		value_figure, caption=f"Option-value heatmaps at step {step:,}"
	)
	plt.close(value_figure)

	policy_figure, policy_axes = plt.subplots(
		1, args.num_options,
		figsize=(4.3 * args.num_options, 4.8),
		dpi=220, constrained_layout=True, squeeze=False,
	)
	for option, axis in enumerate(policy_axes[0]):
		axis.imshow(
			world, origin="lower", extent=(0, width, 0, height), alpha=0.58
		)
		color = option_colors[option % len(option_colors)]
		for action, (dx, dy) in enumerate(action_vectors):
			mask = valid & (policies[option] == action)
			axis.quiver(
				x_grid[mask] + 0.5, y_grid[mask] + 0.5,
				np.full(mask.sum(), dx), np.full(mask.sum(), dy),
				angles="xy", scale_units="xy", scale=1.0,
				color=color, edgecolor="white", linewidth=0.20,
				width=0.009, pivot="middle",
			)
		axis.set_title(policy_title.format(option=option))
		axis.set_xlim(0, width)
		axis.set_ylim(0, height)
		axis.set_xticks([])
		axis.set_yticks([])
	policy_figure.suptitle(
		f"Intra-option greedy policies at step {step:,} | seed={args.seed}\n"
		"Option 0 arrows are red; option 1 arrows are blue.",
	)
	policy_wandb_image = wandb.Image(
		policy_figure, caption=f"Intra-option greedy policy maps at step {step:,}"
	)
	plt.close(policy_figure)

	return {
		value_key: value_wandb_image,
		policy_key: policy_wandb_image,
	}
