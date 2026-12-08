"""Semi-DON with frozen intra-option values on Forager."""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path
import copy
import random

import numpy as np
import pickle
import torch
import torch.nn.functional as F
import torch.optim as optim
import wandb

from don_utils import (
	DeepOptionNetwork,
	IntraOptionReplay,
	option_visualization,
	termination_probability,
)
from forager_env import (
	add_forager_arguments,
	make_forager_env,
	validate_forager_arguments,
)
from replay import observation_tensor


parser = ArgumentParser(
	description="Semi-DON with frozen Q_o(s, a) on Figure 5 Forager"
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--t-steps", type=int, default=10_000_000)
parser.add_argument("--lr1", type=float, default=3e-3)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--adam-beta1", type=float, default=0.9)
parser.add_argument("--adam-beta2", type=float, default=0.999)
parser.add_argument("--adam-eps", type=float, default=1e-5)
parser.add_argument("--num-options", type=int, default=2)
parser.add_argument("--max-option-steps", type=int, default=20)
parser.add_argument(
	"--freeze-start", type=int, default=1_000_000,
	help="environment step after which Q_o(s, a) is frozen",
)
parser.add_argument("--random-termination-prob", type=float, default=0.05,
	help="shared beta when reward is zero and the option is shorter than K_max")
parser.add_argument(
	"--option-visualize-interval", "--option_visualize_interval",
	dest="option_visualize_interval", type=int, default=1_000_000,
	help="steps between option-value and intra-option-policy W&B maps",
)
parser.add_argument("--save", action="store_true")
parser.add_argument("--plot", action="store_true")
parser.add_argument("--save-model", action="store_true")
add_forager_arguments(parser)
args = parser.parse_args()
validate_forager_arguments(args)

if args.num_options < 2:
	raise ValueError("num-options must be at least 2")
if args.max_option_steps <= 0:
	raise ValueError("max-option-steps must be positive")
if not 0.0 <= args.random_termination_prob <= 1.0:
	raise ValueError("random-termination-prob must be in [0, 1]")
if args.option_visualize_interval <= 0:
	raise ValueError("option-visualize-interval must be positive")
if args.freeze_start < 0:
	raise ValueError("freeze-start must be non-negative")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)


env = make_forager_env(args)
input_dim = env.observation_space.shape[0]
num_actions = env.action_space.n

Net = DeepOptionNetwork(input_dim, num_actions, args.num_options).to(device)
Target_net = copy.deepcopy(Net).to(device).eval()
Target_net.requires_grad_(False)
opt = optim.Adam(
	Net.parameters(),
	lr=args.lr1,
	betas=(args.adam_beta1, args.adam_beta2),
	eps=args.adam_eps,
)
intra_replay = IntraOptionReplay(
	args.batch_size, device, max_size=args.replay_size
)
intra_option_values_frozen = False


def freeze_intra_option_values():
	"""Freeze Q_o exactly: its shared encoder and intra-option value head."""
	parameters = [
		*Net.encoder.parameters(), *Net.intra_option_values.parameters(),
	]
	for parameter in parameters:
		parameter.requires_grad_(False)
		parameter.grad = None
		opt.state.pop(parameter, None)
	# Synchronize once so online and target Q_o freeze at the same values.
	Target_net.load_state_dict(Net.state_dict())


def primitive_td_losses():
	"""One-step intra-option updates for Q_Omega and every active Q_o."""
	(
		states, options, actions, next_states, rewards, done, beta,
	) = intra_replay.sample()
	options = options.squeeze(1)
	actions = actions.squeeze(1)
	rewards = rewards.squeeze(1)
	done = done.squeeze(1)
	beta = beta.squeeze(1)
	batch = torch.arange(options.shape[0], device=device)

	output = Net(states)
	option_predictions = output.option_values[batch, options]
	action_predictions = output.intra_option_values[batch, options, actions]
	with torch.no_grad():
		next_output = Target_net(next_states)
		next_greedy_option = next_output.option_values.max(dim=1).values
		next_same_option = next_output.option_values[batch, options]
		next_same_option_action = next_output.intra_option_values[
			batch, options
		].max(dim=1).values
		option_continuation = (
			(1.0 - beta) * next_same_option + beta * next_greedy_option
		)
		action_continuation = (
			(1.0 - beta) * next_same_option_action + beta * next_greedy_option
		)
		option_targets = rewards + (
			(1.0 - done) * args.gamma * option_continuation
		)
		action_targets = rewards + (
			(1.0 - done) * args.gamma * action_continuation
		)

	return (
		F.mse_loss(option_predictions, option_targets),
		F.mse_loss(action_predictions, action_targets),
	)


def train_net():
	option_intra_loss, action_loss = primitive_td_losses()
	loss = (
		option_intra_loss
		if intra_option_values_frozen
		else option_intra_loss + action_loss
	)
	opt.zero_grad()
	loss.backward()
	opt.step()
	return {
		"total": loss.item(),
		"option_intra_td": option_intra_loss.item(),
		"intra_option_action_td": action_loss.item(),
	}


@torch.no_grad()
def select_option(obs):
	state = observation_tensor(obs).unsqueeze(0).to(device)
	if np.random.random() <= args.epsilon:
		return random.randrange(args.num_options)
	return Net(state).option_values.argmax(dim=1).item()


@torch.no_grad()
def select_action(obs, option):
	state = observation_tensor(obs).unsqueeze(0).to(device)
	if np.random.random() <= args.epsilon:
		return env.action_space.sample()
	return Net(state).intra_option_values[0, option].argmax().item()


algorithm_name = "Semi-DON"
filename = (
	f"Semi_DON_Forager_steps_{args.t_steps}_period_{args.reward_period}"
	f"_fov_{args.aperture_size}_batch_{args.batch_size}"
	f"_options_{args.num_options}_kmax_{args.max_option_steps}"
	f"_freeze_{args.freeze_start}_beta_{args.random_termination_prob}"
	f"_lr_{args.lr1}_seed_{args.seed}"
)
wandb.init(
	project="Forager_testbed",
	name=filename,
	group=algorithm_name,
	mode=args.wandb_mode,
	config={
		**vars(args),
		"algorithm": algorithm_name,
		"environment": env.game_name,
		"option_execution": "call-and-return",
		"option_value_update": "one-step intra-option Q-learning",
		"frozen_components": "shared encoder and intra-option value head",
	},
)


returns_array = np.zeros(args.t_steps, dtype=np.float32)
return_window_sum = 0.0
gradient_updates = 0
last_losses = None
state = env.reset()
current_option = None
option_steps = 0
option_selection_counts = np.zeros(args.num_options, dtype=np.int64)
option_selection_events = 0
recent_option_lengths = deque(maxlen=1000)
termination_counts = {"reward": 0, "max_length": 0, "stochastic": 0}

for step in range(args.t_steps):
	if not intra_option_values_frozen and step >= args.freeze_start:
		freeze_intra_option_values()
		intra_option_values_frozen = True
	if current_option is None:
		current_option = select_option(state)
		option_steps = 0
		option_selection_counts[current_option] += 1
		option_selection_events += 1

	action = select_action(state, current_option)
	next_state, reward, done, info = env.step(action)
	option_steps += 1
	beta = termination_probability(
		reward, option_steps, args.max_option_steps, args.random_termination_prob
	)
	terminated = done or np.random.random() < beta
	if done:
		beta = 1.0

	intra_replay.store(
		state, current_option, action, next_state, reward, done, beta
	)
	if terminated:
		recent_option_lengths.append(option_steps)
		if reward != 0.0:
			termination_counts["reward"] += 1
		elif option_steps >= args.max_option_steps:
			termination_counts["max_length"] += 1
		else:
			termination_counts["stochastic"] += 1

	if (
		intra_replay.size() >= args.minimum_replay_history
		and (step + 1) % args.update_frequency == 0
	):
		last_losses = train_net()
		gradient_updates += 1
		if gradient_updates % args.target_update_frequency == 0:
			Target_net.load_state_dict(Net.state_dict())
	if not intra_option_values_frozen and step + 1 >= args.freeze_start:
		freeze_intra_option_values()
		intra_option_values_frozen = True

	returns_array[step] = reward
	return_window_sum += reward
	if step >= args.return_smoothing_window:
		return_window_sum -= returns_array[step - args.return_smoothing_window]
	window_size = min(step + 1, args.return_smoothing_window)

	state = env.reset() if done else next_state
	if terminated:
		current_option = None

	log_training = (step + 1) % args.log_frequency == 0
	visualize_options = (
		args.wandb_mode != "disabled"
		and (
			(step + 1) % args.option_visualize_interval == 0
			or step + 1 == args.t_steps
		)
	)
	if log_training or visualize_options:
		metrics = {}
		if log_training:
			completed_options = sum(termination_counts.values())
			metrics.update({
				"average_reward": return_window_sum / window_size,
				"environment/task_phase": info["task_phase"],
				"gradient_updates": gradient_updates,
				"semi_don/intra_option_values_frozen": float(
					intra_option_values_frozen
				),
				"replay_size/intra_option": intra_replay.size(),
				"option_behavior/mean_duration": (
					float(np.mean(recent_option_lengths))
					if recent_option_lengths else float(option_steps)
				),
			})
			for option in range(args.num_options):
				metrics[
					f"option_behavior/selection_fraction_option_{option}"
				] = option_selection_counts[option] / max(option_selection_events, 1)
			for reason, count in termination_counts.items():
				metrics[
					f"option_behavior/termination_fraction_{reason}"
				] = count / max(completed_options, 1)
			if last_losses is not None:
				metrics.update({
					"loss/total": last_losses["total"],
					"loss/option_intra_td": last_losses["option_intra_td"],
					"loss/intra_option_action_td": (
						last_losses["intra_option_action_td"]
					),
				})
		if visualize_options:
			metrics.update(option_visualization(
				env, args, Net, device, state, step + 1
			))
		wandb.log(metrics, step=step + 1)


if args.save_model:
	Path("models").mkdir(exist_ok=True)
	torch.save(Net.state_dict(), Path("models") / f"{filename}_Net.pt")

if args.plot:
	import matplotlib.pyplot as plt
	plt.plot(returns_array)
	plt.show()

if args.save:
	Path("results").mkdir(exist_ok=True)
	with (Path("results") / f"{filename}_returns.pkl").open("wb") as f:
		pickle.dump(returns_array, f)

env.close()
wandb.finish()
