import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import NamedTuple

class CNN(nn.Module):
	def __init__(self, in_channels, num_actions, conv_channels=32, hidden=256):
		super().__init__()

		self.conv = nn.Conv2d(
			in_channels, conv_channels, kernel_size=3, stride=1
		)

		def size_linear_unit(size, kernel_size=3, stride=1):
			return (size - (kernel_size - 1) - 1) // stride + 1
		num_linear_units = (
			size_linear_unit(10) * size_linear_unit(10) * conv_channels
		)
		self.fc_hidden = nn.Linear(
			in_features=num_linear_units, out_features=hidden
		)
		self.output = nn.Linear(in_features=hidden, out_features=num_actions)

	def forward(self, x):
		x = F.relu(self.conv(x))
		x = F.relu(self.fc_hidden(x.reshape(x.size(0), -1)))
		return self.output(x)

class CNN_three_heads(nn.Module):
	def __init__(self, in_channels, num_actions):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1)

		def size_linear_unit(size, kernel_size=3, stride=1):
			return (size - (kernel_size - 1) - 1) // stride + 1
		num_linear_units = size_linear_unit(10) * size_linear_unit(10) * 32
		self.fc_hidden = nn.Linear(in_features=num_linear_units, out_features=256)
		self.output_1 = nn.Linear(in_features=256, out_features=num_actions)
		self.output_2 = nn.Linear(in_features=256, out_features=num_actions)
		self.output_3 = nn.Linear(in_features=256, out_features=num_actions)

	def forward(self, x):
		x = F.relu(self.conv(x))
		x = F.relu(self.fc_hidden(x.reshape(x.size(0), -1)))
		return self.output_1(x), self.output_2(x), self.output_3(x)

class CNN_half(nn.Module):
	def __init__(self, in_channels, num_actions):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)

		def size_linear_unit(size, kernel_size=3, stride=1):
			return (size - (kernel_size - 1) - 1) // stride + 1
		num_linear_units = size_linear_unit(10) * size_linear_unit(10) * 16
		self.fc_hidden = nn.Linear(in_features=num_linear_units, out_features=128)
		self.output = nn.Linear(in_features=128, out_features=num_actions)

	def forward(self, x):
		x = F.relu(self.conv(x))
		x = F.relu(self.fc_hidden(x.reshape(x.size(0), -1)))
		return self.output(x)


class PTDONOutput(NamedTuple):
	option_values: torch.Tensor
	intra_option_values: torch.Tensor


class IndependentOptionCNN(nn.Module):
	def __init__(
		self, in_channels, num_actions, num_options, conv_channels, hidden
	):
		super().__init__()
		self.options = nn.ModuleList(
			CNN(in_channels, num_actions, conv_channels, hidden)
			for _ in range(num_options)
		)

	def forward(self, inputs):
		return torch.stack([net(inputs) for net in self.options], dim=1)


class PTDON(nn.Module):
	"""Independent PT option models with PT-DQN's exact online capacity."""

	def __init__(self, in_channels, num_actions, num_options):
		super().__init__()
		intra_shape, option_shape = self._allocate(
			in_channels, num_actions, num_options
		)
		self.intra_option_shape = intra_shape
		self.option_value_shape = option_shape
		self.parameter_budget = 2 * self._parameter_count(
			in_channels, num_actions, 16, 128
		)
		self.transient_net = IndependentOptionCNN(
			in_channels, num_actions, num_options, *intra_shape
		)
		self.permanent_net = IndependentOptionCNN(
			in_channels, num_actions, num_options, *intra_shape
		)
		self.option_net = CNN(in_channels, num_options, *option_shape)
		self.parameter_count = sum(p.numel() for p in self.parameters())
		if self.parameter_count != self.parameter_budget:
			raise RuntimeError(
				"PT-DON parameter allocation does not match PT-DQN: "
				f"{self.parameter_count} != {self.parameter_budget}"
			)

	@staticmethod
	def _parameter_count(in_channels, outputs, conv_channels, hidden):
		return (
			conv_channels * (9 * in_channels + 1)
			+ hidden * (64 * conv_channels + 1)
			+ outputs * (hidden + 1)
		)

	@classmethod
	def _allocate(cls, in_channels, num_actions, num_options):
		budget = 2 * cls._parameter_count(
			in_channels, num_actions, 16, 128
		)
		option_shapes = {}
		for conv_channels in range(1, 33):
			for hidden in range(1, 257):
				size = cls._parameter_count(
					in_channels, num_options, conv_channels, hidden
				)
				option_shapes.setdefault(size, []).append(
					(conv_channels, hidden)
				)

		candidates = []
		for conv_channels in range(1, 33):
			for hidden in range(1, 257):
				intra_shape = (conv_channels, hidden)
				intra_size = cls._parameter_count(
					in_channels, num_actions, *intra_shape
				)
				remaining = budget - 2 * num_options * intra_size
				for option_shape in option_shapes.get(remaining, ()):
					option_size = cls._parameter_count(
						in_channels, num_options, *option_shape
					)
					candidates.append((
						abs(intra_size - option_size),
						abs(hidden - 8 * conv_channels)
						+ abs(option_shape[1] - 8 * option_shape[0]),
						intra_shape,
						option_shape,
					))
		if not candidates:
			raise ValueError(
				"no exact PT-DON parameter allocation found for "
				f"in_channels={in_channels}, num_actions={num_actions}, "
				f"num_options={num_options}"
			)
		_, _, intra_shape, option_shape = min(candidates)
		return intra_shape, option_shape

	def forward(self, inputs):
		return PTDONOutput(
			option_values=self.option_net(inputs),
			intra_option_values=(
				self.permanent_net(inputs) + self.transient_net(inputs)
			),
		)


class DON(nn.Module):
	"""Independent option models with DQN's exact online capacity."""

	def __init__(self, in_channels, num_actions, num_options):
		super().__init__()
		intra_shape, option_shape = self._allocate(
			in_channels, num_actions, num_options
		)
		self.intra_option_shape = intra_shape
		self.option_value_shape = option_shape
		self.parameter_budget = self._parameter_count(
			in_channels, num_actions, 32, 256
		)
		self.intra_option_net = IndependentOptionCNN(
			in_channels, num_actions, num_options, *intra_shape
		)
		self.option_net = CNN(in_channels, num_options, *option_shape)
		self.parameter_count = sum(p.numel() for p in self.parameters())
		if self.parameter_count != self.parameter_budget:
			raise RuntimeError(
				"DON parameter allocation does not match DQN: "
				f"{self.parameter_count} != {self.parameter_budget}"
			)

	@staticmethod
	def _parameter_count(in_channels, outputs, conv_channels, hidden):
		return (
			conv_channels * (9 * in_channels + 1)
			+ hidden * (64 * conv_channels + 1)
			+ outputs * (hidden + 1)
		)

	@classmethod
	def _allocate(cls, in_channels, num_actions, num_options):
		budget = cls._parameter_count(
			in_channels, num_actions, 32, 256
		)
		option_shapes = {}
		for conv_channels in range(1, 33):
			for hidden in range(1, 257):
				size = cls._parameter_count(
					in_channels, num_options, conv_channels, hidden
				)
				option_shapes.setdefault(size, []).append(
					(conv_channels, hidden)
				)

		candidates = []
		for conv_channels in range(1, 33):
			for hidden in range(1, 257):
				intra_shape = (conv_channels, hidden)
				intra_size = cls._parameter_count(
					in_channels, num_actions, *intra_shape
				)
				remaining = budget - num_options * intra_size
				for option_shape in option_shapes.get(remaining, ()):
					option_size = cls._parameter_count(
						in_channels, num_options, *option_shape
					)
					candidates.append((
						abs(intra_size - option_size),
						abs(hidden - 8 * conv_channels)
						+ abs(option_shape[1] - 8 * option_shape[0]),
						intra_shape,
						option_shape,
					))
		if not candidates:
			raise ValueError(
				"no exact DON parameter allocation found for "
				f"in_channels={in_channels}, num_actions={num_actions}, "
				f"num_options={num_options}"
			)
		_, _, intra_shape, option_shape = min(candidates)
		return intra_shape, option_shape

	def forward(self, inputs):
		return PTDONOutput(
			option_values=self.option_net(inputs),
			intra_option_values=self.intra_option_net(inputs),
		)
