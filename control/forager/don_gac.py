"""Deep option network with GAC on option and intra-option decisions."""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path
import copy
import itertools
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


def str2bool(value):
	if isinstance(value, bool):
		return value
	if value.lower() in ("true", "1", "yes"):
		return True
	if value.lower() in ("false", "0", "no"):
		return False
	raise ValueError("align must be true or false")


class RetrospectiveRevaluation:
	"""Fixed-size reservoir of historical greedy decisions and action gaps."""

	def __init__(self, max_size, batch_size, device):
		self.memory = []
		self.max_size = max_size
		self.batch_size = batch_size
		self.device = device
		self.num_seen = 0

	def store(self, state, action, margin):
		decision = (state.detach().cpu(), action.detach().cpu(), margin.detach().cpu())
		self.num_seen += 1
		if len(self.memory) < self.max_size:
			self.memory.append(decision)
		else:
			index = random.randrange(self.num_seen)
			if index < self.max_size:
				self.memory[index] = decision

	def sample(self):
		batch = random.sample(self.memory, min(len(self.memory), self.batch_size))
		states, actions, margins = map(torch.stack, zip(*batch))
		return states.to(self.device), actions.to(self.device), margins.to(self.device)

	def size(self):
		return len(self.memory)


parser = ArgumentParser(
	description="Deep one-step intra-option Q-learning with GAC on Forager Figure 5"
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
parser.add_argument("--random-termination-prob", type=float, default=0.05,
	help="shared beta when reward is zero and the option is shorter than K_max")
parser.add_argument(
	"--option-visualize-interval", "--option_visualize_interval",
	dest="option_visualize_interval", type=int, default=1_000_000,
	help="steps between option-value and intra-option-policy W&B maps",
)
parser.add_argument("--revalue-period", "--revalue_period", type=int, default=50_000,
	help="environment steps between revaluations; 0 disables GAC revaluation")
parser.add_argument("--revalue-start", "--revalue_start", type=int, default=None,
	help="first revaluation step (default: one revalue period)")
parser.add_argument("--revalue-samples", "--revalue_samples", type=int, default=None,
	help="replay states sampled per event (default: batch-size)")
parser.add_argument("--rho", type=float, default=0.5,
	help="fraction of each historical action gap to preserve")
parser.add_argument("--gac-weight", "--gac_weight", type=float, default=1.0,
	help="coefficient on the sum of all GAC hinge losses")
parser.add_argument(
	"--min-consolidation-margin", "--min_consolidation_margin",
	type=float, default=0.0,
	help="discard retrospective decisions with a smaller action gap",
)
parser.add_argument("--align", type=str2bool, default=True,
	help="require online/target greedy-decision agreement")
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
if args.replay_size % 10 != 0:
	raise ValueError("replay-size must be divisible by 10 for the GAC memory ratio")
args.revaluation_size = args.replay_size // 10
if args.revalue_period < 0:
	raise ValueError("revalue-period must be non-negative")
if args.revalue_start is None:
	args.revalue_start = args.revalue_period
if args.revalue_start < 0:
	raise ValueError("revalue-start must be non-negative")
if args.revalue_samples is None:
	args.revalue_samples = args.batch_size
if not 0 < args.revalue_samples <= args.replay_size:
	raise ValueError("revalue-samples must be between 1 and replay-size")
if not 0.0 <= args.rho <= 1.0:
	raise ValueError("rho must be in [0, 1]")
if args.gac_weight < 0.0:
	raise ValueError("gac-weight must be non-negative")
if args.min_consolidation_margin < 0.0:
	raise ValueError("min-consolidation-margin must be non-negative")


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
# Q_Omega has one auxiliary memory; every learned Q_o has its own memory.
option_revaluation = RetrospectiveRevaluation(
	args.revaluation_size, args.batch_size, device
)
intra_option_revaluations = [
	RetrospectiveRevaluation(args.revaluation_size, args.batch_size, device)
	for _ in range(args.num_options)
]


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
		option_targets = rewards + (1.0 - done) * args.gamma * (
			(1.0 - beta) * next_same_option + beta * next_greedy_option
		)
		action_targets = rewards + (1.0 - done) * args.gamma * (
			(1.0 - beta) * next_same_option_action + beta * next_greedy_option
		)

	return (
		F.mse_loss(option_predictions, option_targets),
		F.mse_loss(action_predictions, action_targets),
	)


def gac_memory_loss(memory, value_selector):
	if memory.size() == 0:
		return torch.zeros((), device=device)
	states, historical_actions, margins = memory.sample()
	q_values = value_selector(Net(states))
	greedy_q = q_values.gather(1, historical_actions)
	competitor_q = q_values.clone()
	competitor_q.scatter_(1, historical_actions, -torch.inf)
	competitor_q = competitor_q.max(dim=1, keepdim=True).values
	return torch.relu(
		competitor_q - greedy_q + args.rho * margins
	).mean()


def gac_losses():
	option_loss = gac_memory_loss(
		option_revaluation, lambda output: output.option_values
	)
	intra_losses = [
		gac_memory_loss(
			memory,
			lambda output, option=option: output.intra_option_values[:, option],
		)
		for option, memory in enumerate(intra_option_revaluations)
	]
	intra_total = torch.stack(intra_losses).sum()
	return option_loss, intra_total


def train_net():
	option_intra_loss, action_loss = primitive_td_losses()
	option_gac_loss, intra_gac_loss = gac_losses()
	td_loss = option_intra_loss + action_loss
	gac_loss = option_gac_loss + intra_gac_loss
	loss = td_loss + args.gac_weight * gac_loss
	opt.zero_grad()
	loss.backward()
	opt.step()
	return {
		"total": loss.item(),
		"td_total": td_loss.item(),
		"option_intra_td": option_intra_loss.item(),
		"intra_option_action_td": action_loss.item(),
		"gac_total": gac_loss.item(),
		"gac_option": option_gac_loss.item(),
		"gac_intra_options": intra_gac_loss.item(),
	}


@torch.no_grad()
def consolidate(states, online_q, target_q, memory):
	"""Apply the same aligned greedy-gap admission rule as DQN-GAC."""
	online_top = online_q.topk(2, dim=1)
	actions = online_top.indices[:, :1]
	margins = online_top.values[:, :1] - online_top.values[:, 1:2]
	keep = margins.squeeze(1) >= args.min_consolidation_margin

	if args.align:
		target_top = target_q.topk(2, dim=1)
		keep &= actions.squeeze(1) == target_top.indices[:, 0]
		target_margins = target_top.values[:, :1] - target_top.values[:, 1:2]
		margins = torch.minimum(margins, target_margins)
		keep &= margins.squeeze(1) >= args.min_consolidation_margin

	accepted = 0
	for state, action, margin in zip(states[keep], actions[keep], margins[keep]):
		memory.store(state, action, margin)
		accepted += 1
	return accepted


@torch.no_grad()
def revalue():
	"""Periodically fill separate Q_Omega and Q_o GAC reservoirs."""
	sample_size = min(args.revalue_samples, intra_replay.size())
	candidates = random.sample(list(intra_replay.memory), sample_size)
	accepted = {"option": 0, "intra_options": [0] * args.num_options}

	for start in range(0, len(candidates), args.batch_size):
		batch = list(itertools.islice(candidates, start, start + args.batch_size))
		states = torch.stack([transition[0] for transition in batch]).to(device)
		online = Net(states)
		target = Target_net(states)
		accepted["option"] += consolidate(
			states, online.option_values, target.option_values, option_revaluation
		)
		for option, memory in enumerate(intra_option_revaluations):
			accepted["intra_options"][option] += consolidate(
				states,
				online.intra_option_values[:, option],
				target.intra_option_values[:, option],
				memory,
			)
	return len(candidates), accepted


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


algorithm_name = "DON w/ GAC"
filename = (
	f"DON_GAC_Forager_steps_{args.t_steps}_reward_period_{args.reward_period}"
	f"_options_{args.num_options}_kmax_{args.max_option_steps}"
	f"_revalue_period_{args.revalue_period}_rho_{args.rho}_align_{args.align}"
	f"_gac_memory_{args.revaluation_size}_gac_weight_{args.gac_weight}"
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
		"gac_heads": "Q_Omega and every Q_o",
		"boundary_information_used_by_agent": False,
	},
)


returns_array = np.zeros(args.t_steps, dtype=np.float32)
return_window_sum = 0.0
gradient_updates = 0
revaluation_events = 0
last_losses = None
last_revaluation = (0, {"option": 0, "intra_options": [0] * args.num_options})
last_target_refresh = 0
state = env.reset()
current_option = None
option_steps = 0
option_selection_counts = np.zeros(args.num_options, dtype=np.int64)
option_selection_events = 0
recent_option_lengths = deque(maxlen=1000)
termination_counts = {"reward": 0, "max_length": 0, "stochastic": 0}

for step in range(args.t_steps):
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

	# This schedule is deliberately independent of Forager's reward period.
	if (
		args.revalue_period > 0
		and step + 1 >= args.revalue_start
		and (step + 1 - args.revalue_start) % args.revalue_period == 0
		and intra_replay.size() >= args.minimum_replay_history
	):
		last_revaluation = revalue()
		revaluation_events += 1

	# Preserve lagged-target alignment when refresh and revaluation coincide.
	if (
		gradient_updates > 0
		and gradient_updates % args.target_update_frequency == 0
		and gradient_updates != last_target_refresh
	):
		Target_net.load_state_dict(Net.state_dict())
		last_target_refresh = gradient_updates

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
				"replay_size/intra_option": intra_replay.size(),
				"option_behavior/mean_duration": (
					float(np.mean(recent_option_lengths))
					if recent_option_lengths else float(option_steps)
				),
				"gac/memory_capacity_per_head": args.revaluation_size,
				"gac/memory_size_option": option_revaluation.size(),
				"gac/revaluation_events": revaluation_events,
				"gac/last_sampled": last_revaluation[0],
				"gac/last_accepted_option": last_revaluation[1]["option"],
			})
			for option in range(args.num_options):
				metrics.update({
					f"option_behavior/selection_fraction_option_{option}": (
						option_selection_counts[option]
						/ max(option_selection_events, 1)
					),
					f"gac/memory_size_intra_option_{option}": (
						intra_option_revaluations[option].size()
					),
					f"gac/last_accepted_intra_option_{option}": (
						last_revaluation[1]["intra_options"][option]
					),
				})
			for reason, count in termination_counts.items():
				metrics[
					f"option_behavior/termination_fraction_{reason}"
				] = count / max(completed_options, 1)
			if last_losses is not None:
				for name, value in last_losses.items():
					metrics[f"loss/{name}"] = value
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
