"""PPO for the continuing two-biome Forager experiment.

The model and defaults follow Supplement 14.3--14.4.1 of the Forager paper.
The clipped objective, GAE, and value clipping follow CleanRL's PPO reference.
"""

from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections import defaultdict
from pathlib import Path
import math
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import wandb

from forager_env import (
	DEFAULT_APERTURE,
	DEFAULT_EXPIRY_TIME,
	DEFAULT_REWARD_PERIOD,
	make_forager_env,
)
from replay import observation_tensor


def layer_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
	nn.init.orthogonal_(layer.weight, gain)
	nn.init.zeros_(layer.bias)
	return layer


class ForagerPolicyBody(nn.Module):
	"""Paper PPO body: visual encoder, scalar context, then 512/64 MLP."""

	def __init__(self, input_dim: int, scalar_dim: int = 5):
		super().__init__()
		if input_dim <= scalar_dim:
			raise ValueError("input dimension must include visual features")
		self.visual_dim = input_dim - scalar_dim
		self.visual_encoder = layer_init(nn.Linear(self.visual_dim, 64))
		self.visual_norm = nn.LayerNorm(64)
		self.hidden = layer_init(nn.Linear(64 + scalar_dim, 512))
		self.hidden_norm = nn.LayerNorm(512)
		self.output = layer_init(nn.Linear(512, 64))
		self.output_norm = nn.LayerNorm(64)

	def forward(self, observations: torch.Tensor) -> torch.Tensor:
		observations = observations.reshape(observations.shape[0], -1)
		visual = torch.tanh(self.visual_norm(
			self.visual_encoder(observations[:, :self.visual_dim])
		))
		hidden = torch.cat((visual, observations[:, self.visual_dim:]), dim=-1)
		hidden = torch.tanh(self.hidden_norm(self.hidden(hidden)))
		return torch.tanh(self.output_norm(self.output(hidden)))


class PPOAgent(nn.Module):
	"""Independent actor and critic networks, as specified in the paper."""

	def __init__(self, input_dim: int, num_actions: int):
		super().__init__()
		self.actor_body = ForagerPolicyBody(input_dim)
		self.critic_body = ForagerPolicyBody(input_dim)
		self.actor = layer_init(nn.Linear(64, num_actions), gain=0.01)
		self.critic = layer_init(nn.Linear(64, 1), gain=1.0)

	def get_value(self, observations: torch.Tensor) -> torch.Tensor:
		return self.critic(self.critic_body(observations)).squeeze(-1)

	def get_action_and_value(
		self,
		observations: torch.Tensor,
		actions: torch.Tensor | None = None,
	):
		distribution = Categorical(
			logits=self.actor(self.actor_body(observations))
		)
		if actions is None:
			actions = distribution.sample()
		return (
			actions,
			distribution.log_prob(actions),
			distribution.entropy(),
			self.get_value(observations),
		)

	def representation(self, observations: torch.Tensor) -> torch.Tensor:
		"""Penultimate critic representation used by the plasticity metric."""
		return self.critic_body(observations)

	def optimizer_groups(self, actor_lr: float, critic_lr: float):
		return (
			{"params": [*self.actor_body.parameters(), *self.actor.parameters()],
			 "lr": actor_lr},
			{"params": [*self.critic_body.parameters(), *self.critic.parameters()],
			 "lr": critic_lr},
		)


@torch.no_grad()
def stable_rank_percent(representation: torch.Tensor, threshold: float = 0.99):
	"""99%-mass stable rank, scaled by the maximum attainable rank.

	This is the definition used in Dohare et al. (2024): the smallest number
	of leading singular values whose cumulative mass exceeds 99%.
	"""
	representation = representation.float()
	singular_values = torch.linalg.svdvals(representation)
	total = singular_values.sum()
	if singular_values.numel() == 0 or total <= torch.finfo(total.dtype).eps:
		return 0.0
	rank = torch.searchsorted(
		singular_values.cumsum(0), threshold * total, right=True
	).add(1).clamp_max(singular_values.numel())
	return 100.0 * rank.item() / singular_values.numel()


def representation_sample(
	observations: torch.Tensor,
	max_samples: int,
	rng: np.random.Generator,
):
	"""Random diagnostic sample without perturbing the policy's RNG stream."""
	sample_size = min(observations.shape[0], max_samples)
	indices = rng.choice(observations.shape[0], sample_size, replace=False)
	indices = torch.as_tensor(indices, device=observations.device)
	return observations[indices]


def compute_gae(
	rewards: torch.Tensor,
	values: torch.Tensor,
	dones: torch.Tensor,
	next_value: torch.Tensor,
	next_done: torch.Tensor,
	gamma: float,
	gae_lambda: float,
):
	"""CleanRL-style GAE with bootstrap across non-terminal rollout cuts."""
	advantages = torch.zeros_like(rewards)
	last_gae = torch.zeros((), device=rewards.device)
	for index in reversed(range(rewards.shape[0])):
		if index == rewards.shape[0] - 1:
			next_nonterminal = 1.0 - next_done
			next_values = next_value
		else:
			next_nonterminal = 1.0 - dones[index + 1]
			next_values = values[index + 1]
		delta = (
			rewards[index] + gamma * next_values * next_nonterminal
			- values[index]
		)
		last_gae = (
			delta + gamma * gae_lambda * next_nonterminal * last_gae
		)
		advantages[index] = last_gae
	return advantages, advantages + values


def clipped_value_loss(
	new_values: torch.Tensor,
	old_values: torch.Tensor,
	returns: torch.Tensor,
	clip_coef: float,
	clip_values: bool,
):
	if not clip_values:
		return 0.5 * (new_values - returns).square().mean()
	unclipped = (new_values - returns).square()
	clipped_values = old_values + (new_values - old_values).clamp(
		-clip_coef, clip_coef
	)
	clipped = (clipped_values - returns).square()
	return 0.5 * torch.maximum(unclipped, clipped).mean()


def add_common_arguments(parser: ArgumentParser) -> None:
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--t-steps", type=int, default=10_000_000)
	parser.add_argument("--actor-lr", type=float, default=3e-4)
	parser.add_argument("--critic-lr-scale", type=float, default=0.1)
	parser.add_argument("--rollout-steps", type=int, default=2_048)
	parser.add_argument("--update-epochs", type=int, default=4)
	parser.add_argument("--num-minibatches", type=int, default=32)
	parser.add_argument("--clip-coef", type=float, default=0.2)
	parser.add_argument("--ent-coef", type=float, default=0.01)
	parser.add_argument("--vf-coef", type=float, default=0.5)
	parser.add_argument("--gae-lambda", type=float, default=0.95)
	parser.add_argument("--max-grad-norm", type=float, default=0.5)
	parser.add_argument("--adam-beta1", type=float, default=0.9)
	parser.add_argument("--adam-beta2", type=float, default=0.999)
	parser.add_argument("--adam-eps", type=float, default=1e-5)
	parser.add_argument(
		"--norm-adv", action=BooleanOptionalAction,
		default=True,
	)
	parser.add_argument(
		"--clip-vloss", action=BooleanOptionalAction,
		default=True,
	)
	parser.add_argument("--aperture-size", type=int, default=DEFAULT_APERTURE)
	parser.add_argument("--reward-period", type=int, default=DEFAULT_REWARD_PERIOD)
	parser.add_argument("--expiry-time", type=int, default=DEFAULT_EXPIRY_TIME)
	parser.add_argument("--gamma", type=float, default=0.99)
	parser.add_argument("--return-smoothing-window", type=int, default=10_000)
	parser.add_argument("--log-frequency", type=int, default=1_000)
	parser.add_argument("--stable-rank-frequency", type=int, default=100_000)
	parser.add_argument("--stable-rank-samples", type=int, default=2_000)
	parser.add_argument(
		"--wandb-mode", choices=("online", "offline", "disabled"),
		default="online",
	)
	parser.add_argument("--save", action="store_true")
	parser.add_argument("--plot", action="store_true")
	parser.add_argument("--save-model", action="store_true")


def validate_common_arguments(args: Namespace) -> None:
	positive = (
		"t_steps", "actor_lr", "critic_lr_scale", "rollout_steps",
		"update_epochs", "num_minibatches", "clip_coef", "vf_coef",
		"gae_lambda", "max_grad_norm", "return_smoothing_window",
		"log_frequency", "stable_rank_frequency", "stable_rank_samples",
	)
	for name in positive:
		if getattr(args, name) <= 0:
			raise ValueError(f"{name.replace('_', '-')} must be positive")
	if args.rollout_steps < args.num_minibatches:
		raise ValueError("rollout-steps must be at least num-minibatches")
	if not 0.0 <= args.gamma <= 1.0:
		raise ValueError("gamma must be in [0, 1]")
	if not 0.0 <= args.ent_coef:
		raise ValueError("ent-coef must be nonnegative")
	if not 0.0 < args.gae_lambda <= 1.0:
		raise ValueError("gae-lambda must be in (0, 1]")
	if args.aperture_size <= 0 or args.aperture_size % 2 == 0:
		raise ValueError("aperture-size must be a positive odd integer")
	if args.reward_period <= 1 or args.reward_period % 2:
		raise ValueError("reward-period must be an even integer greater than one")
	if args.expiry_time <= 0:
		raise ValueError("expiry-time must be positive")


def optimize_ppo(
	agent: PPOAgent,
	optimizer: optim.Optimizer,
	buffers: dict[str, torch.Tensor],
	args: Namespace,
):
	batch_size = buffers["observations"].shape[0]
	statistics = defaultdict(float)
	updates = 0
	for _ in range(args.update_epochs):
		permutation = np.random.permutation(batch_size)
		for indices in np.array_split(
			permutation, min(args.num_minibatches, batch_size)
		):
			indices = torch.as_tensor(indices, device=buffers["actions"].device)
			_, new_log_prob, entropy, new_value = agent.get_action_and_value(
				buffers["observations"][indices], buffers["actions"][indices]
			)
			log_ratio = new_log_prob - buffers["log_probs"][indices]
			ratio = log_ratio.exp()
			advantages = buffers["advantages"][indices]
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
				new_value, buffers["values"][indices],
				buffers["returns"][indices], args.clip_coef, args.clip_vloss,
			)
			entropy = entropy.mean()
			loss = policy_loss - args.ent_coef * entropy + args.vf_coef * value_loss

			optimizer.zero_grad(set_to_none=True)
			loss.backward()
			nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
			optimizer.step()

			with torch.no_grad():
				approx_kl = ((ratio - 1.0) - log_ratio).mean()
				clip_fraction = (
					(ratio - 1.0).abs() > args.clip_coef
				).float().mean()
			statistics["loss/policy"] += policy_loss.item()
			statistics["loss/value"] += value_loss.item()
			statistics["loss/entropy"] += entropy.item()
			statistics["ppo/approx_kl"] += approx_kl.item()
			statistics["ppo/clip_fraction"] += clip_fraction.item()
			updates += 1
	return {key: value / updates for key, value in statistics.items()}, updates


def train(args: Namespace) -> None:
	validate_common_arguments(args)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False
	torch.manual_seed(args.seed)
	np.random.seed(args.seed)
	random.seed(args.seed)

	env = make_forager_env(args)
	input_dim = env.observation_space.shape[0]
	agent = PPOAgent(input_dim, env.action_space.n).to(device)
	critic_lr = args.actor_lr * args.critic_lr_scale
	optimizer = optim.Adam(
		agent.optimizer_groups(args.actor_lr, critic_lr),
		betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps,
	)

	algorithm_name = "PPO"
	filename = (
		f"PPO_Forager_steps_{args.t_steps}_period_{args.reward_period}"
		f"_fov_{args.aperture_size}_rollout_{args.rollout_steps}"
		f"_lr_{args.actor_lr}_seed_{args.seed}"
	)
	wandb.init(
		project="Forager_testbed", name=filename, group=algorithm_name,
		mode=args.wandb_mode,
		config={
			**vars(args), "critic_lr": critic_lr,
			"algorithm": algorithm_name, "environment": env.game_name,
			"network": "independent 64-512-64 LayerNorm/Tanh actor-critic",
			"stable_rank_definition": "99% singular-value mass, scaled to 100",
		},
	)

	returns_array = np.zeros(args.t_steps, dtype=np.float32)
	return_window_sum = 0.0
	global_step = 0
	gradient_updates = 0
	next_log_step = args.log_frequency
	next_rank_step = args.stable_rank_frequency
	rank_rng = np.random.default_rng(args.seed + 900_001)
	state = observation_tensor(env.reset()).to(device)
	next_done = torch.zeros((), device=device)
	info = {"task_phase": env.task_phase}

	while global_step < args.t_steps:
		rollout_length = min(args.rollout_steps, args.t_steps - global_step)
		observations = torch.empty((rollout_length, input_dim), device=device)
		actions = torch.empty(rollout_length, dtype=torch.long, device=device)
		log_probs = torch.empty(rollout_length, device=device)
		rewards = torch.empty(rollout_length, device=device)
		dones = torch.empty(rollout_length, device=device)
		values = torch.empty(rollout_length, device=device)

		for rollout_step in range(rollout_length):
			observations[rollout_step].copy_(state)
			dones[rollout_step] = next_done
			with torch.no_grad():
				action, log_prob, _, value = agent.get_action_and_value(
					state.unsqueeze(0)
				)
			actions[rollout_step] = action.squeeze(0)
			log_probs[rollout_step] = log_prob.squeeze(0)
			values[rollout_step] = value.squeeze(0)

			next_state, reward, done, info = env.step(action.item())
			rewards[rollout_step] = reward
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

		with torch.no_grad():
			next_value = agent.get_value(state.unsqueeze(0)).squeeze(0)
			advantages, returns = compute_gae(
				rewards, values, dones, next_value, next_done,
				args.gamma, args.gae_lambda,
			)
		buffers = {
			"observations": observations,
			"actions": actions,
			"log_probs": log_probs,
			"values": values,
			"advantages": advantages,
			"returns": returns,
		}
		training_metrics, update_count = optimize_ppo(
			agent, optimizer, buffers, args
		)
		gradient_updates += update_count

		log_training = global_step >= next_log_step or global_step == args.t_steps
		log_rank = global_step >= next_rank_step or global_step == args.t_steps
		if log_training or log_rank:
			metrics = {}
			if log_training:
				window_size = min(global_step, args.return_smoothing_window)
				metrics.update(training_metrics)
				metrics.update({
					"average_reward": return_window_sum / window_size,
					"environment/task_phase": info["task_phase"],
					"gradient_updates": gradient_updates,
				})
				while next_log_step <= global_step:
					next_log_step += args.log_frequency
			if log_rank:
				with torch.no_grad():
					sample = representation_sample(
						observations, args.stable_rank_samples, rank_rng
					)
					features = agent.representation(sample)
				metrics["plasticity/stable_rank"] = stable_rank_percent(features)
				while next_rank_step <= global_step:
					next_rank_step += args.stable_rank_frequency
			wandb.log(metrics, step=global_step)

	if args.save_model:
		Path("models").mkdir(exist_ok=True)
		torch.save(agent.state_dict(), Path("models") / f"{filename}_agent.pt")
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
	parser = ArgumentParser(description="PPO on the Figure 5 Forager task")
	add_common_arguments(parser)
	return parser.parse_args()


if __name__ == "__main__":
	train(parse_args())
