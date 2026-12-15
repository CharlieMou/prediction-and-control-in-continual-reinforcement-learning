"""Permanent-transient deep option network on the two-biome Forager task."""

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
	DeepOptionOutput,
	IntraOptionReplay,
	option_visualization,
	termination_probability,
)
from forager_env import (
	add_forager_arguments,
	make_forager_env,
	validate_forager_arguments,
)
from model import PTDON
from replay import observation_tensor


class PTDONView(torch.nn.Module):
	"""Expose PT-DON through the visualization network interface."""

	def __init__(self, permanent_net, transient_net=None, option_net=None):
		super().__init__()
		self.permanent_net = permanent_net
		self.transient_net = transient_net
		self.option_net = option_net

	def forward(self, inputs):
		intra_option_values = self.permanent_net(inputs)
		if self.transient_net is not None:
			intra_option_values = intra_option_values + self.transient_net(inputs)
		option_values = (
			self.option_net(inputs)
			if self.option_net is not None
			else intra_option_values.amax(dim=2)
		)
		return DeepOptionOutput(option_values, intra_option_values)


class PermanentIntraOptionReplay:
	"""PT-DQN consolidation samples augmented with option identity."""

	def __init__(self, max_size):
		self.memory = deque(maxlen=max_size)

	def store(self, obs, option, action, permanent_value):
		value = permanent_value.detach().cpu().item()
		self.memory.append((
			observation_tensor(obs),
			torch.tensor([option], dtype=torch.int64),
			torch.tensor([action], dtype=torch.int64),
			torch.tensor([value], dtype=torch.float32),
		))

	def size(self):
		return len(self.memory)


class IntraOptionDiagnostics:
	"""PT-DQN action-gap diagnostics conditioned on the replayed option."""

	def __init__(self, seed):
		self.rng = random.Random(seed + 200_000)
		self.recent_average_q = deque(maxlen=1000)

	@torch.no_grad()
	def action_gap_metrics(self, net, replay, device):
		if replay.size() == 0:
			return {}
		batch_size = min(replay.batch_size, replay.size())
		batch = self.rng.sample(list(replay.memory), batch_size)
		states = torch.stack([transition[0] for transition in batch]).to(device)
		options = torch.stack([transition[1] for transition in batch]).to(
			device
		).squeeze(1)
		indices = torch.arange(batch_size, device=device)
		q_values = net(states).intra_option_values[indices, options]
		top_two = q_values.topk(2, dim=1).values
		mean_gap = (top_two[:, 0] - top_two[:, 1]).mean().item()
		mean_q = q_values.mean().item()
		self.recent_average_q.append(mean_q)
		average_q = sum(self.recent_average_q) / len(self.recent_average_q)
		return {
			"action_gap/mean": mean_gap,
			"average_q/recent": average_q,
			"relative_action_gap/mean": (
				mean_gap / (abs(average_q) + 1e-8)
			),
		}


parser = ArgumentParser(description="PT-DON on the Figure 5 Forager task")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--t-steps", type=int, default=10_000_000)
parser.add_argument("--lr1", type=float, default=1e-8,
		help="permanent intra-option SGD learning rate")
parser.add_argument("--lr2", type=float, default=1e-3,
		help="transient and inter-option Adam learning rate")
parser.add_argument("--update", type=int, default=10_000,
		help="permanent update / transient decay interval")
parser.add_argument("--decay", type=float, default=0.95)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--adam-beta1", type=float, default=0.9)
parser.add_argument("--adam-beta2", type=float, default=0.999)
parser.add_argument("--adam-eps", type=float, default=1e-5)
parser.add_argument("--num-options", type=int, default=2)
parser.add_argument("--max-option-steps", type=int, default=20)
parser.add_argument("--random-termination-prob", type=float, default=0.05,
		help="shared beta when reward is zero and option length is below K_max")
parser.add_argument(
	"--option-visualize-interval", "--option_visualize_interval",
	dest="option_visualize_interval", type=int, default=1_000_000,
	help="steps between PT-DON option visualizations",
)
parser.add_argument("--save", action="store_true")
parser.add_argument("--plot", action="store_true")
parser.add_argument("--save-model", action="store_true")
add_forager_arguments(parser)
args = parser.parse_args()
validate_forager_arguments(args)

if args.update <= args.batch_size:
	raise ValueError("update must be greater than batch-size")
if not 0.0 <= args.decay <= 1.0:
	raise ValueError("decay must be in [0, 1]")
if args.num_options < 2:
	raise ValueError("num-options must be at least 2")
if args.max_option_steps <= 0:
	raise ValueError("max-option-steps must be positive")
if not 0.0 <= args.random_termination_prob <= 1.0:
	raise ValueError("random-termination-prob must be in [0, 1]")
if args.option_visualize_interval <= 0:
	raise ValueError("option-visualize-interval must be positive")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)


env = make_forager_env(args)
input_dim = env.observation_space.shape[0]
num_actions = env.action_space.n

Net = PTDON(input_dim, num_actions, args.num_options).to(device)
T_Net = Net.transient_net
P_Net = Net.permanent_net
Option_Net = Net.option_net
Target_T_Net = copy.deepcopy(T_Net).to(device).eval().requires_grad_(False)
Target_Option_Net = copy.deepcopy(Option_Net).to(device).eval().requires_grad_(
	False
)
Permanent_Net = PTDONView(P_Net)

T_opt = optim.Adam(
	itertools.chain(T_Net.parameters(), Option_Net.parameters()),
	lr=args.lr2,
	betas=(args.adam_beta1, args.adam_beta2),
	eps=args.adam_eps,
)
P_opt = optim.SGD(P_Net.parameters(), lr=args.lr1)
T_criterion = torch.nn.MSELoss()
P_criterion = torch.nn.MSELoss()

intra_replay = IntraOptionReplay(
	args.batch_size, device, max_size=args.replay_size
)
permanent_replay = PermanentIntraOptionReplay(args.update)
diagnostics = IntraOptionDiagnostics(args.seed)


def train_fast_networks():
	"""One-step inter-option Q and transient intra-option Q updates."""
	(
		states, options, actions, next_states, rewards, done, beta,
	) = intra_replay.sample()
	options, actions, rewards, done, beta = (
		tensor.squeeze(1) for tensor in (options, actions, rewards, done, beta)
	)
	batch = torch.arange(options.numel(), device=device)

	with torch.no_grad():
		p_predictions = P_Net(states)[batch, options, actions]
		q_next = P_Net(next_states) + Target_T_Net(next_states)
		next_intra_values = q_next[batch, options].amax(dim=1)
		next_option_values = Target_Option_Net(next_states)
		next_same_option = next_option_values[batch, options]
		next_best_option = next_option_values.amax(dim=1)
		bootstrap_mask = 1.0 - done
		intra_targets = rewards + bootstrap_mask * args.gamma * torch.lerp(
			next_intra_values, next_best_option, beta
		)
		option_targets = rewards + bootstrap_mask * args.gamma * torch.lerp(
			next_same_option, next_best_option, beta
		)

	t_predictions = T_Net(states)[batch, options, actions]
	option_predictions = Option_Net(states)[batch, options]
	intra_loss = T_criterion(p_predictions + t_predictions, intra_targets)
	option_loss = F.mse_loss(option_predictions, option_targets)
	loss = intra_loss + option_loss
	T_opt.zero_grad()
	loss.backward()
	T_opt.step()
	return {
		"total": loss.item(),
		"transient_intra_option_td": intra_loss.item(),
		"inter_option_td": option_loss.item(),
	}


def train_permanent_network():
	"""Consolidate each visited option exactly as in PT-DQN."""
	u_steps = permanent_replay.size() // args.batch_size - 1
	if u_steps <= 0:
		return 0.0
	loss_sum = 0.0
	for p_update in range(u_steps):
		batch_data = list(itertools.islice(
			permanent_replay.memory,
			p_update * args.batch_size,
			(p_update + 1) * args.batch_size,
		))
		states, options, actions, old_p_values = map(
			torch.stack, zip(*batch_data)
		)
		states = states.to(device)
		options = options.to(device).squeeze(1)
		actions = actions.to(device).squeeze(1)
		old_p_values = old_p_values.to(device).squeeze(1)
		indices = torch.arange(options.numel(), device=device)
		with torch.no_grad():
			t_predictions = T_Net(states)[indices, options, actions]
		p_predictions = P_Net(states)[indices, options, actions]
		loss = P_criterion(p_predictions, old_p_values + t_predictions)
		P_opt.zero_grad()
		loss.backward()
		P_opt.step()
		loss_sum += loss.item()
	return loss_sum / u_steps


@torch.no_grad()
def select_option(obs):
	state = observation_tensor(obs).unsqueeze(0).to(device)
	if np.random.random() <= args.epsilon:
		return random.randrange(args.num_options)
	return Option_Net(state).argmax(dim=1).item()


@torch.no_grad()
def select_action(obs, option):
	state = observation_tensor(obs).unsqueeze(0).to(device)
	p_values = P_Net(state)[0, option]
	q_values = p_values + T_Net(state)[0, option]
	action = (
		env.action_space.sample()
		if np.random.random() <= args.epsilon
		else q_values.argmax().item()
	)
	return p_values[action], action


algorithm_name = "PT-DON"
filename = (
	f"PT_DON_Forager_steps_{args.t_steps}_period_{args.reward_period}"
	f"_fov_{args.aperture_size}_batch_{args.batch_size}"
	f"_options_{args.num_options}_kmax_{args.max_option_steps}"
	f"_beta_{args.random_termination_prob}_update_{args.update}"
	f"_decay_{args.decay}_lrP_{args.lr1}_lrT_{args.lr2}_seed_{args.seed}"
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
		"option_value_update": "one-step inter-option Q-learning",
		"intra_option_update": "permanent-transient one-step Q-learning",
		"encoder_sharing": "none across options, PT components, or Q_Omega",
		"model_parameter_count": Net.parameter_count,
		"pt_dqn_parameter_budget": Net.parameter_budget,
		"intra_option_hidden": Net.intra_option_hidden,
		"option_value_hidden": Net.option_value_hidden,
	},
)


returns_array = np.zeros(args.t_steps, dtype=np.float32)
return_window_sum = 0.0
gradient_updates = 0
last_fast_losses = None
last_p_loss = None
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

	p_value, action = select_action(state, current_option)
	next_state, reward, done, info = env.step(action)
	option_steps += 1
	beta = termination_probability(
		reward, option_steps, args.max_option_steps,
		args.random_termination_prob,
	)
	terminated = done or np.random.random() < beta
	if done:
		beta = 1.0

	intra_replay.store(
		state, current_option, action, next_state, reward, done, beta
	)
	permanent_replay.store(state, current_option, action, p_value)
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
		last_fast_losses = train_fast_networks()
		gradient_updates += 1
		if gradient_updates % args.target_update_frequency == 0:
			Target_T_Net.load_state_dict(T_Net.state_dict())
			Target_Option_Net.load_state_dict(Option_Net.state_dict())

	if (step + 1) % args.update == 0:
		last_p_loss = train_permanent_network()
		with torch.no_grad():
			for parameter in T_Net.parameters():
				parameter.mul_(args.decay)

	returns_array[step] = reward
	return_window_sum += reward
	if step >= args.return_smoothing_window:
		return_window_sum -= returns_array[
			step - args.return_smoothing_window
		]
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
			metrics.update(diagnostics.action_gap_metrics(
				Net, intra_replay, device
			))
			metrics.update({
				"average_reward": return_window_sum / window_size,
				"environment/task_phase": info["task_phase"],
				"gradient_updates": gradient_updates,
				"replay_size/intra_option": intra_replay.size(),
				"pt/permanent_replay_size": permanent_replay.size(),
				"option_behavior/mean_duration": (
					float(np.mean(recent_option_lengths))
					if recent_option_lengths else float(option_steps)
				),
			})
			for option in range(args.num_options):
				metrics[
					f"option_behavior/selection_fraction_option_{option}"
				] = option_selection_counts[option] / max(
					option_selection_events, 1
				)
			for reason, count in termination_counts.items():
				metrics[
					f"option_behavior/termination_fraction_{reason}"
				] = count / max(completed_options, 1)
			if last_fast_losses is not None:
				metrics.update({
					"loss/total_fast": last_fast_losses["total"],
					"loss/transient_intra_option_td": (
						last_fast_losses["transient_intra_option_td"]
					),
					"loss/inter_option_td": (
						last_fast_losses["inter_option_td"]
					),
				})
			if last_p_loss is not None:
				metrics["loss/permanent_intra_option"] = last_p_loss
		if visualize_options:
			metrics.update(option_visualization(
				env, args, Net, device, state, step + 1
			))
			metrics.update(option_visualization(
				env, args, Permanent_Net, device, state, step + 1,
				value_key=(
					"pt_don/permanent_intra_option_value_heatmap"
				),
				policy_key=(
					"pt_don/permanent_intra_option_value_policy"
				),
				value_title=(
					"Option {option}: max_a Q_o^(P)(s, a)"
				),
				policy_title=(
					"Option {option}: greedy Q_o^(P)(s, a)"
				),
				value_label="max_a Q_o^(P)(s, a)",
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
	with (Path("results") / f"{filename}_returns.pkl").open("wb") as file:
		pickle.dump(returns_array, file)

env.close()
wandb.finish()
