"""Networks for the Figure 5 Forager experiments."""

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
	"""Flattened input and two LayerNorm/ReLU hidden layers.

	The historical class name is retained so the three agent implementations do
	not need an algorithm-level rewrite.
	"""

	def __init__(self, input_dim, num_actions, hidden=64):
		super().__init__()
		if isinstance(hidden, int):
			hidden = (hidden, hidden)
		hidden1, hidden2 = hidden
		if hidden1 <= 0 or hidden2 <= 0:
			raise ValueError("hidden dimensions must be positive")
		self.hidden = (hidden1, hidden2)
		self.fc1 = nn.Linear(input_dim, hidden1)
		self.ln1 = nn.LayerNorm(hidden1)
		self.fc2 = nn.Linear(hidden1, hidden2)
		self.ln2 = nn.LayerNorm(hidden2)
		self.output = nn.Linear(hidden2, num_actions)
		self._initialize()

	def _initialize(self):
		for layer in (self.fc1, self.fc2):
			nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
			nn.init.zeros_(layer.bias)
		nn.init.trunc_normal_(
			self.output.weight, std=1.0 / math.sqrt(self.fc2.out_features)
		)
		nn.init.zeros_(self.output.bias)

	def forward(self, x):
		x = x.reshape(x.size(0), -1)
		x = F.relu(self.ln1(self.fc1(x)))
		x = F.relu(self.ln2(self.fc2(x)))
		return self.output(x)


class CNN_half(CNN):
	"""Half-width network used for each PT-DQN component."""

	def __init__(self, input_dim, num_actions):
		super().__init__(input_dim, num_actions, hidden=32)


class PTDONOutput(NamedTuple):
	option_values: torch.Tensor
	intra_option_values: torch.Tensor


class IndependentOptionCNN(nn.Module):
	"""A separate PT-DQN-style CNN for every intra-option value function."""

	def __init__(self, input_dim, num_actions, num_options, hidden):
		super().__init__()
		self.options = nn.ModuleList(
			CNN(input_dim, num_actions, hidden=hidden)
			for _ in range(num_options)
		)

	def forward(self, inputs):
		return torch.stack([network(inputs) for network in self.options], dim=1)


class PTDON(nn.Module):
	"""Capacity-matched independent-encoder model for PT-DON.

	The option-value model and all option-specific permanent/transient models
	share the exact online parameter budget of PT-DQN's two ``CNN_half``
	components.  Every component retains CNN's two Linear/LayerNorm/ReLU blocks;
	only their widths differ.
	"""

	REFERENCE_HIDDEN = 32

	def __init__(self, input_dim, num_actions, num_options):
		super().__init__()
		intra_hidden, option_hidden = self._allocate_hidden_dimensions(
			input_dim, num_actions, num_options
		)
		self.intra_option_hidden = intra_hidden
		self.option_value_hidden = option_hidden
		self.parameter_budget = 2 * self._cnn_parameter_count(
			input_dim, num_actions,
			(self.REFERENCE_HIDDEN, self.REFERENCE_HIDDEN),
		)

		self.transient_net = IndependentOptionCNN(
			input_dim, num_actions, num_options, intra_hidden
		)
		self.permanent_net = IndependentOptionCNN(
			input_dim, num_actions, num_options, intra_hidden
		)
		self.option_net = CNN(
			input_dim, num_options, hidden=option_hidden
		)
		self.parameter_count = sum(
			parameter.numel() for parameter in self.parameters()
		)
		if self.parameter_count != self.parameter_budget:
			raise RuntimeError(
				"PT-DON parameter allocation does not match PT-DQN: "
				f"{self.parameter_count} != {self.parameter_budget}"
			)

	@staticmethod
	def _cnn_parameter_count(input_dim, output_dim, hidden):
		hidden1, hidden2 = hidden
		return (
			(input_dim + 3) * hidden1
			+ hidden1 * hidden2
			+ (3 + output_dim) * hidden2
			+ output_dim
		)

	@classmethod
	def _allocate_hidden_dimensions(
		cls, input_dim, num_actions, num_options
	):
		"""Find balanced integer widths satisfying the parameter budget exactly."""
		budget = 2 * cls._cnn_parameter_count(
			input_dim, num_actions,
			(cls.REFERENCE_HIDDEN, cls.REFERENCE_HIDDEN),
		)
		max_hidden = 2 * cls.REFERENCE_HIDDEN
		option_widths_by_size = {}
		for hidden1 in range(1, max_hidden + 1):
			for hidden2 in range(1, max_hidden + 1):
				size = cls._cnn_parameter_count(
					input_dim, num_options, (hidden1, hidden2)
				)
				option_widths_by_size.setdefault(size, []).append(
					(hidden1, hidden2)
				)

		candidates = []
		for hidden1 in range(1, max_hidden + 1):
			for hidden2 in range(1, max_hidden + 1):
				intra_hidden = (hidden1, hidden2)
				intra_size = cls._cnn_parameter_count(
					input_dim, num_actions, intra_hidden
				)
				remaining = budget - 2 * num_options * intra_size
				for option_hidden in option_widths_by_size.get(remaining, ()):
					widths = (*intra_hidden, *option_hidden)
					candidates.append((
						max(widths) - min(widths),
						abs(hidden1 - hidden2)
						+ abs(option_hidden[0] - option_hidden[1]),
						intra_hidden,
						option_hidden,
					))
		if not candidates:
			raise ValueError(
				"no exact PT-DON parameter allocation found for "
				f"input_dim={input_dim}, num_actions={num_actions}, "
				f"num_options={num_options}"
			)
		_, _, intra_hidden, option_hidden = min(candidates)
		return intra_hidden, option_hidden

	def forward(self, inputs):
		intra_option_values = (
			self.permanent_net(inputs) + self.transient_net(inputs)
		)
		return PTDONOutput(
			option_values=self.option_net(inputs),
			intra_option_values=intra_option_values,
		)


class UnendingCNN(nn.Module):
	"""Paper convolutional encoder plus the existing LayerNorm DQN head."""

	def __init__(
		self,
		input_dim,
		num_actions,
		image_shape,
		hidden=64,
		conv_channels=16,
	):
		super().__init__()
		self.image_shape = tuple(image_shape)
		self.image_size = math.prod(self.image_shape)
		self.scalar_size = input_dim - self.image_size
		if self.scalar_size < 0:
			raise ValueError("input_dim is smaller than the RGB image")

		channels = self.image_shape[-1]
		self.conv1 = nn.Conv2d(channels, conv_channels, kernel_size=1, stride=1)
		self.conv_ln1 = nn.LayerNorm(conv_channels)
		self.conv2 = nn.Conv2d(
			conv_channels, conv_channels, kernel_size=3, stride=1, padding=1
		)
		self.conv_ln2 = nn.LayerNorm(conv_channels)
		vision_size = self.image_shape[0] * self.image_shape[1] * conv_channels
		self.fc1 = nn.Linear(vision_size + self.scalar_size, hidden)
		self.ln1 = nn.LayerNorm(hidden)
		self.fc2 = nn.Linear(hidden, hidden)
		self.ln2 = nn.LayerNorm(hidden)
		self.output = nn.Linear(hidden, num_actions)
		self._initialize()

	def _initialize(self):
		for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
			nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
			nn.init.zeros_(layer.bias)
		nn.init.trunc_normal_(
			self.output.weight, std=1.0 / math.sqrt(self.fc2.out_features)
		)
		nn.init.zeros_(self.output.bias)

	def _conv_layer(self, x, conv, layer_norm):
		x = conv(x).permute(0, 2, 3, 1)
		x = F.relu(layer_norm(x))
		return x.permute(0, 3, 1, 2)

	def forward(self, inputs):
		image = inputs[:, :self.image_size].reshape(
			inputs.size(0), *self.image_shape
		).permute(0, 3, 1, 2)
		scalars = inputs[:, self.image_size:]
		vision = self._conv_layer(image, self.conv1, self.conv_ln1)
		vision = self._conv_layer(vision, self.conv2, self.conv_ln2)
		x = torch.cat((vision.reshape(inputs.size(0), -1), scalars), dim=1)
		x = F.relu(self.ln1(self.fc1(x)))
		x = F.relu(self.ln2(self.fc2(x)))
		return self.output(x)


class UnendingCNN_half(UnendingCNN):
	"""Half-width UnendingCNN used for each PT-DQN component."""

	def __init__(self, input_dim, num_actions, image_shape):
		super().__init__(input_dim, num_actions, image_shape, hidden=32)
