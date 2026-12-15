"""Permanent-transient deep option network for continual MinAtar."""

from argparse import ArgumentParser
from collections import deque
from configparser import ConfigParser
from pathlib import Path
import copy
import itertools
import pickle
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import wandb

from CL_envs_fixed import CL_envs_func, NUM_TASK_STAGES, TASK_SEQUENCE
from diagnostics import ContinualDiagnostics
from gym_wrapper import BaseEnv
from model import PTDON


def observation_tensor(observation):
	return torch.as_tensor(
		np.moveaxis(observation, 2, 0), dtype=torch.float32
	)


class OptionReplay:
	def __init__(self, batch_size, device, max_size=100_000):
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
		batch = random.sample(self.memory, self.batch_size)
		return tuple(
			field.to(self.device)
			for field in map(torch.stack, zip(*batch))
		)

	def size(self):
		return len(self.memory)


class PermanentOptionReplay:
	def __init__(self, max_size):
		self.memory = deque(maxlen=max_size)

	def store(self, obs, option, action, permanent_value):
		self.memory.append((
			observation_tensor(obs),
			torch.tensor([option], dtype=torch.int64),
			torch.tensor([action], dtype=torch.int64),
			permanent_value.detach().cpu().reshape(1),
		))

	def size(self):
		return len(self.memory)


class GreedyOptionPolicy(torch.nn.Module):
	"""Primitive-action values under the greedy option, for diagnostics."""

	def __init__(self, net):
		super().__init__()
		self.net = net

	def forward(self, states):
		output = self.net(states)
		batch = torch.arange(states.shape[0], device=states.device)
		options = output.option_values.argmax(dim=1)
		return output.intra_option_values[batch, options]


def termination_probability(reward, option_steps):
	if reward != 0.0 or option_steps >= args.max_option_steps:
		return 1.0
	return args.random_termination_prob


OPTION_COLORS = np.asarray([
	(220, 50, 47), (38, 139, 210), (133, 153, 0), (211, 54, 130),
	(181, 137, 0), (108, 113, 196), (42, 161, 152), (203, 75, 22),
], dtype=np.uint8)
PERMANENT_VISUALIZATION_START = 3_000_000
CHANNEL_COLORS = np.asarray([
	(235, 235, 235), (253, 174, 107), (166, 217, 106), (128, 177, 211),
	(188, 128, 189), (255, 255, 153), (179, 179, 179),
], dtype=np.uint8)


def policy_frame(observation, option, action, scale=12):
	"""Color the option border and its selected primitive-action slot alike."""
	board = np.full((*observation.shape[:2], 3), 8, dtype=np.uint8)
	for channel, color in enumerate(CHANNEL_COLORS[:observation.shape[2]]):
		mask = observation[:, :, channel]
		board[mask] = np.maximum(board[mask], color)
	board = board.repeat(scale, axis=0).repeat(scale, axis=1)
	color = OPTION_COLORS[option % len(OPTION_COLORS)]
	border = 4
	frame = np.pad(
		board, ((border, border), (border, border), (0, 0)),
		constant_values=8,
	)
	frame[:border] = frame[-border:] = color
	frame[:, :border] = frame[:, -border:] = color

	footer = np.full((20, frame.shape[1], 3), 18, dtype=np.uint8)
	edges = np.linspace(0, frame.shape[1], 7, dtype=np.int64)
	for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
		footer[2:-2, left + 2:right - 2] = color if index == action else 48
	return np.concatenate((frame, footer), axis=0)


@torch.inference_mode()
def policy_image(game, step, permanent_only):
	game_index = TASK_SEQUENCE.index(game)
	seed = args.seed + 500_000 + 10_000 * game_index + step
	video_env = BaseEnv(
		game, seed=seed, use_minimal_action_set=False,
		use_minimal_observation=False,
	)
	video_env.action_space.seed(seed)
	rng = np.random.RandomState(seed)
	state = video_env.reset()
	option = None
	option_steps = 0
	frames = []
	frame_stride = max(args.visualization_steps // 25, 1)
	for rollout_step in range(args.visualization_steps):
		state_tensor = observation_tensor(state).unsqueeze(0).to(device)
		if option is None:
			option = Option_Net(state_tensor).argmax(dim=1).item()
			option_steps = 0
		action_values = P_Net(state_tensor)[0, option]
		if not permanent_only:
			action_values = action_values + T_Net(state_tensor)[0, option]
		action = action_values.argmax().item()
		if rollout_step % frame_stride == 0:
			frames.append(policy_frame(state, option, action))
		next_state, reward, done, _ = video_env.step(action)
		option_steps += 1
		beta = termination_probability(reward, option_steps)
		terminated = done or rng.random_sample() < beta
		state = video_env.reset() if done else next_state
		if terminated:
			option = None
	video_env.close()
	frames = frames[:25]
	columns = min(5, len(frames))
	rows = (len(frames) + columns - 1) // columns
	canvas = np.zeros(
		(rows * frames[0].shape[0], columns * frames[0].shape[1], 3),
		dtype=np.uint8,
	)
	for index, frame in enumerate(frames):
		row, column = divmod(index, columns)
		height, width = frame.shape[:2]
		canvas[row * height:(row + 1) * height,
			column * width:(column + 1) * width] = frame
	kind = "permanent" if permanent_only else "permanent + transient"
	return wandb.Image(
		canvas,
		caption=(
			f"{game}: {kind}; border = option; bottom slots = "
			"[noop, left, up, right, down, fire]"
		),
	)


def policy_visualizations(step, current_game):
	metrics = {}
	if step >= PERMANENT_VISUALIZATION_START:
		metrics.update({
			f"pt_don/permanent_policy_{game}": policy_image(game, step, True)
			for game in TASK_SEQUENCE
		})
	metrics["option_visualization/intra_option_policy"] = policy_image(
		current_game, step, False
	)
	return metrics


parser = ArgumentParser(description="PT-DON for continual MinAtar")
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--env-name', type=str, default="all")
parser.add_argument('--t-steps', type=int, default=NUM_TASK_STAGES * 500_000)
parser.add_argument('--switch', type=int, default=500_000)
parser.add_argument('--lr1', type=float, default=0.1)
parser.add_argument('--lr2', type=float, default=0.1)
parser.add_argument('--update', type=int, default=50_000)
parser.add_argument('--decay', type=float, default=0)
parser.add_argument('--batch-size', type=int, default=64)
parser.add_argument('--num-options', type=int, default=2)
parser.add_argument('--max-option-steps', type=int, default=50)
parser.add_argument('--random-termination-prob', type=float, default=0.01)
parser.add_argument('--eval-frequency', type=int, default=50_000)
parser.add_argument('--eval-episodes', type=int, default=5)
parser.add_argument('--eval-max-steps', type=int, default=10_000)
parser.add_argument('--eval-epsilon', type=float, default=0.001)
parser.add_argument('--visualization-frequency', type=int, default=50_000)
parser.add_argument('--visualization-steps', type=int, default=250)
parser.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'),
		default='online')
parser.add_argument('--save', action="store_true")
parser.add_argument('--plot', action="store_true")
parser.add_argument('--save-model', action="store_true")
args = parser.parse_args()

if args.t_steps != NUM_TASK_STAGES * args.switch:
	raise ValueError("t-steps must equal switch * NUM_TASK_STAGES")
if args.update <= args.batch_size:
	raise ValueError("update must be greater than batch-size")
if args.num_options < 2:
	raise ValueError("num-options must be at least 2")
if args.max_option_steps <= 0:
	raise ValueError("max-option-steps must be positive")
if not 0.0 <= args.random_termination_prob <= 1.0:
	raise ValueError("random-termination-prob must be in [0, 1]")
if not 0.0 <= args.decay <= 1.0:
	raise ValueError("decay must be in [0, 1]")
if min(
	args.eval_frequency, args.eval_episodes, args.eval_max_steps,
	args.visualization_frequency, args.visualization_steps,
) <= 0:
	raise ValueError("evaluation and visualization parameters must be positive")
if args.switch % args.eval_frequency != 0:
	raise ValueError("eval-frequency must divide switch")
if not 0.0 <= args.eval_epsilon <= 1.0:
	raise ValueError("eval-epsilon must be in [0, 1]")

config = ConfigParser()
config.read('misc_params.cfg')
misc_param = config[args.env_name]
gamma = float(misc_param['gamma'])
epsilon = float(misc_param['epsilon'])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)

task_index = 0
env = CL_envs_func(args.env_name, args.seed, task_index)
in_channels = env.observation_space.shape[2]
num_actions = env.action_space.n

Net = PTDON(in_channels, num_actions, args.num_options).to(device)
T_Net = Net.transient_net
P_Net = Net.permanent_net
Option_Net = Net.option_net
Target_T_Net = copy.deepcopy(T_Net).eval().requires_grad_(False)
Target_Option_Net = copy.deepcopy(Option_Net).eval().requires_grad_(False)
Policy_Net = GreedyOptionPolicy(Net)

T_opt = optim.Adam(
	itertools.chain(T_Net.parameters(), Option_Net.parameters()), lr=args.lr2
)
P_opt = optim.SGD(P_Net.parameters(), lr=args.lr1)
criterion = torch.nn.MSELoss()
exp_replay = OptionReplay(args.batch_size, device)
exp_replay_PM = PermanentOptionReplay(args.update)
diagnostics = ContinualDiagnostics(
	args.seed, gamma, args.eval_episodes, args.eval_max_steps, args.eval_epsilon
)


def train_fast_networks():
	states, options, actions, next_states, rewards, done, beta = (
		exp_replay.sample()
	)
	options, actions, rewards, done, beta = (
		tensor.squeeze(1) for tensor in (options, actions, rewards, done, beta)
	)
	batch = torch.arange(options.numel(), device=device)
	with torch.no_grad():
		p_predictions = P_Net(states)[batch, options, actions]
		next_intra = (
			P_Net(next_states) + Target_T_Net(next_states)
		)[batch, options].amax(dim=1)
		next_options = Target_Option_Net(next_states)
		next_same_option = next_options[batch, options]
		next_best_option = next_options.amax(dim=1)
		bootstrap = 1.0 - done
		intra_targets = rewards + bootstrap * gamma * torch.lerp(
			next_intra, next_best_option, beta
		)
		option_targets = rewards + bootstrap * gamma * torch.lerp(
			next_same_option, next_best_option, beta
		)
	t_predictions = T_Net(states)[batch, options, actions]
	option_predictions = Option_Net(states)[batch, options]
	intra_loss = criterion(p_predictions + t_predictions, intra_targets)
	option_loss = F.mse_loss(option_predictions, option_targets)
	loss = intra_loss + option_loss
	T_opt.zero_grad()
	loss.backward()
	T_opt.step()
	return loss.item(), intra_loss.item(), option_loss.item()


def train_permanent_network():
	u_steps = exp_replay_PM.size() // args.batch_size - 1
	loss_sum = 0.0
	for update_index in range(u_steps):
		batch_data = list(itertools.islice(
			exp_replay_PM.memory,
			update_index * args.batch_size,
			(update_index + 1) * args.batch_size,
		))
		states, options, actions, old_p_values = map(
			torch.stack, zip(*batch_data)
		)
		states = states.to(device)
		options = options.to(device).squeeze(1)
		actions = actions.to(device).squeeze(1)
		old_p_values = old_p_values.to(device).squeeze(1)
		batch = torch.arange(options.numel(), device=device)
		with torch.no_grad():
			t_predictions = T_Net(states)[batch, options, actions]
		p_predictions = P_Net(states)[batch, options, actions]
		loss = criterion(p_predictions, old_p_values + t_predictions)
		P_opt.zero_grad()
		loss.backward()
		P_opt.step()
		loss_sum += loss.item()
	return loss_sum / u_steps


@torch.no_grad()
def select_option(observation):
	if np.random.random() <= epsilon:
		return random.randrange(args.num_options)
	state = observation_tensor(observation).unsqueeze(0).to(device)
	return Option_Net(state).argmax(dim=1).item()


@torch.no_grad()
def select_action(observation, option):
	state = observation_tensor(observation).unsqueeze(0).to(device)
	p_values = P_Net(state)[0, option]
	q_values = p_values + T_Net(state)[0, option]
	action = (
		env.action_space.sample()
		if np.random.random() <= epsilon else q_values.argmax().item()
	)
	return p_values[action], action


filename = (
	f"PT_DON_env_{args.env_name}_gamma_{gamma}_steps_{args.t_steps}"
	f"_switch_{args.switch}_options_{args.num_options}"
	f"_kmax_{args.max_option_steps}_beta_{args.random_termination_prob}"
	f"_update_{args.update}_decay_{args.decay}_lr1_{args.lr1}"
	f"_lr2_{args.lr2}_batch_{args.batch_size}_seed_{args.seed}"
)
return_smoothing_window = 10_000
wandb.init(
	project="MinAtar_testbed", name=filename, group="PT-DON",
	mode=args.wandb_mode,
	config={
		**vars(args), "algorithm": "PT-DON", "task_sequence": list(TASK_SEQUENCE),
		"gamma": gamma, "epsilon": epsilon,
		"return_smoothing_window": return_smoothing_window,
		"option_execution": "call-and-return",
		"option_value_update": "one-step inter-option Q-learning",
		"permanent_visualization_start": PERMANENT_VISUALIZATION_START,
		"model_parameter_count": Net.parameter_count,
		"pt_dqn_parameter_budget": Net.parameter_budget,
		"intra_option_shape": Net.intra_option_shape,
		"option_value_shape": Net.option_value_shape,
	},
)

returns_array = np.zeros(args.t_steps)
avg_return = epi_return = return_window_sum = 0.0
state = env.reset()
current_option = None
option_steps = 0
option_selection_counts = np.zeros(args.num_options, dtype=np.int64)
option_selection_events = 0
recent_option_lengths = deque(maxlen=1000)
termination_counts = {"reward": 0, "max_length": 0, "stochastic": 0}
last_losses = None
last_p_loss = None

for step in range(args.t_steps):
	metrics = {}
	if step > 0 and step % args.switch == 0:
		task_index += 1
		env.close()
		env = CL_envs_func(args.env_name, args.seed, task_index)
		state = env.reset()
		avg_return = epi_return = 0.0
		current_option = None
		option_steps = 0
		diagnostics.start_training_phase()

	if current_option is None:
		current_option = select_option(state)
		option_steps = 0
		option_selection_counts[current_option] += 1
		option_selection_events += 1

	p_value, action = select_action(state, current_option)
	next_state, reward, done, _ = env.step(action)
	epi_return += reward
	option_steps += 1
	beta = termination_probability(reward, option_steps)
	terminated = done or np.random.random() < beta
	if done:
		beta = 1.0
	exp_replay.store(
		state, current_option, action, next_state, reward, done, beta
	)
	exp_replay_PM.store(state, current_option, action, p_value)

	if terminated:
		recent_option_lengths.append(option_steps)
		if reward != 0.0:
			termination_counts["reward"] += 1
		elif option_steps >= args.max_option_steps:
			termination_counts["max_length"] += 1
		else:
			termination_counts["stochastic"] += 1

	if exp_replay.size() >= args.batch_size:
		last_losses = train_fast_networks()
	if (step + 1) % args.update == 0:
		last_p_loss = train_permanent_network()
		with torch.no_grad():
			for parameter in T_Net.parameters():
				parameter.mul_(args.decay)
	if (step + 1) % 1000 == 0:
		Target_T_Net.load_state_dict(T_Net.state_dict())
		Target_Option_Net.load_state_dict(Option_Net.state_dict())
		metrics.update(diagnostics.action_gap_metrics(
			Policy_Net, exp_replay, device, env.game_name
		))
		completed_options = max(sum(termination_counts.values()), 1)
		metrics["option_behavior/mean_duration"] = (
			float(np.mean(recent_option_lengths))
			if recent_option_lengths else float(option_steps)
		)
		for option, count in enumerate(option_selection_counts):
			metrics[f"option_behavior/selection_fraction_option_{option}"] = (
				count / max(option_selection_events, 1)
			)
		for reason, count in termination_counts.items():
			metrics[f"option_behavior/termination_fraction_{reason}"] = (
				count / completed_options
			)

	state = env.reset() if done else next_state
	if terminated:
		current_option = None
	if done:
		avg_return = 0.99 * avg_return + 0.01 * epi_return
		epi_return = 0.0

	returns_array[step] = copy.copy(avg_return)
	return_window_sum += returns_array[step]
	if step >= return_smoothing_window:
		return_window_sum -= returns_array[step - return_smoothing_window]
	smoothed_return = (
		returns_array[step] / return_smoothing_window
		if step < return_smoothing_window - 1
		else return_window_sum / return_smoothing_window
	)
	if (step + 1) % args.eval_frequency == 0:
		completed_stages = (step + 1) // args.switch
		metrics.update(diagnostics.evaluation_metrics(
			Policy_Net, device, completed_stages
		))
	if (step + 1) % args.visualization_frequency == 0:
		metrics.update(policy_visualizations(step + 1, env.game_name))
	if (step + 1) % 2000 == 0:
		if last_losses is not None:
			metrics.update({
				"loss/total_fast": last_losses[0],
				"loss/transient_intra_option_td": last_losses[1],
				"loss/inter_option_td": last_losses[2],
			})
		if last_p_loss is not None:
			metrics["loss/permanent_intra_option"] = last_p_loss
	metrics["episodic_return_10000"] = smoothed_return
	wandb.log(metrics, step=step)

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
