import os
import math
import torch
import torch.nn as nn
import numpy as np

from system_config import SystemConfig
from helpers import value_transform, reward_transform

# Class for the representation network
# Takes the raw game state (batch, input_channels, H, W) and produces an abstract,
# hidden state of the same spatial size (batch, hidden_channels, H, W)
# Conv2d with kernel_size=3, padding=1 preserves H and W for any grid_size
class RepNet(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int):
        super().__init__()
        self.input_channels = input_channels
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, input_channels, grid_size, grid_size)
        # returns: (batch, hidden_channels, grid_size, grid_size)
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            if x.shape[0] == self.input_channels:
                x = x.unsqueeze(0)
            else:
                x = x.unsqueeze(1)
        x = x.float()
        return self.layers(x)


# Class for the policy network
# Takes an abstract state as input and produces raw logits over actions (softmax is applied externally in MCTS)
class PolNet(nn.Module):
    def __init__(self, abstract_state_size: int, hidden_layer: int, num_actions: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(abstract_state_size, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(start_dim=1)
        return self.layers(x)


# Class for the dynamics network
# Takes an abstract state (B, C, H, W) and an action, produces the next abstract state (B, C, H, W)
# The action is encoded as one-hot spatial planes concatenated channel-wise with the abstract state
# This is the standard MuZero approach: dynamics stay spatial so the network can learn
# position-aware transitions (e.g. paddle-moved-left) without flattening to a huge MLP.
class DynNet(nn.Module):
    def __init__(self, hidden_channels: int, num_actions: int):
        super().__init__()
        self.num_actions = num_actions
        # Input channels: abstract state channels + one channel per action (one-hot plane)
        self.layers = nn.Sequential(
            nn.Conv2d(hidden_channels + num_actions, hidden_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    # Function for converting action(s) to one-hot spatial planes of shape (B, num_actions, H, W)
    def _action_planes(self, action: int | list | tuple | np.ndarray | torch.Tensor, B: int, H: int, W: int, device) -> torch.Tensor:
        planes = torch.zeros(B, self.num_actions, H, W, device=device)
        if isinstance(action, (list, tuple, np.ndarray)):
            for i, a in enumerate(action):
                planes[i, int(a)] = 1.0
        elif isinstance(action, torch.Tensor):
            action = action.long()
            if action.dim() == 0:
                planes[:, action.item()] = 1.0
            else:
                for i, a in enumerate(action):
                    planes[i, a.item()] = 1.0
        else:
            planes[:, int(action)] = 1.0
        return planes

    def forward(self, abstract_state: torch.Tensor, action: int | list | tuple | np.ndarray | torch.Tensor) -> torch.Tensor:
        B, C, H, W = abstract_state.shape
        action_planes = self._action_planes(action, B, H, W, abstract_state.device)
        x = torch.cat([abstract_state, action_planes], dim=1)
        return self.layers(x)


# Class for the value network
# Takes an abstract state as input and produces logits over the categorical value support (val_zone bins)
# The scalar value is recovered externally via value_transform()
class ValNet(nn.Module):
    def __init__(self, abstract_state_input: int, hidden_layer: int, val_zone: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(abstract_state_input, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, val_zone),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(start_dim=1)
        return self.layers(x)


# Class for the reward network
# Takes the same (abstract_state || action_planes) tensor used by DynNet,
# applies global average pooling, then predicts the immediate reward as a scalar
class RewNet(nn.Module):
    def __init__(self, hidden_channels: int, num_actions: int, hidden_layer: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(hidden_channels + num_actions, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, 1),
        )

    def forward(self, state_action: torch.Tensor) -> torch.Tensor:
        # state_action: (B, hidden_channels + num_actions, H, W)
        return self.fc(self.pool(state_action).flatten(1))


# Class for the initial inference network
# Combines the representation, policy and value networks for the initial step of the game
class InitialInferenceNet(nn.Module):
    def __init__(self, rep_net: RepNet, pol_net: PolNet, val_net: ValNet):
        super().__init__()
        self.rep_net: RepNet = rep_net
        self.pol_net: PolNet = pol_net
        self.val_net: ValNet = val_net

    def forward(self, game_state: torch.Tensor) -> tuple:
        abstract_state = self.rep_net(game_state)
        policy = self.pol_net(abstract_state)
        value = self.val_net(abstract_state)
        return abstract_state, policy, value


# Class for the recurrent inference network
# Combines the dynamics, policy, value and reward networks for the subsequent steps of the game
class RecurrentInferenceNet(nn.Module):
    def __init__(self, dyn_net: DynNet, pol_net: PolNet, val_net: ValNet, rew_net: RewNet):
        super().__init__()
        self.dyn_net: DynNet = dyn_net
        self.pol_net: PolNet = pol_net
        self.val_net: ValNet = val_net
        self.rew_net: RewNet = rew_net

    def forward(self, abstract_state: torch.Tensor, action: int | list | tuple | np.ndarray | torch.Tensor) -> tuple:
        B, C, H, W = abstract_state.shape
        action_planes = self.dyn_net._action_planes(action, B, H, W, abstract_state.device)
        state_action = torch.cat([abstract_state, action_planes], dim=1)
        next_abstract_state = self.dyn_net.layers(state_action)
        policy = self.pol_net(next_abstract_state)
        value = self.val_net(next_abstract_state)
        reward = self.rew_net(state_action)
        return next_abstract_state, policy, value, reward


# Class for managing the neural networks and their training
# Wraps all sub-networks and exposes inference and checkpoint methods
class NetworkManager(nn.Module):
    def __init__(self, 
                 system_config: SystemConfig, 
                 rep_net: RepNet = None, 
                 dyn_net: DynNet = None, 
                 pol_net: PolNet = None, 
                 val_net: ValNet = None, 
                 rew_net: RewNet = None):
        
        super().__init__()
        # Use symmetric support around zero so negative value targets are representable.
        self.value_support = math.ceil(math.sqrt(max(abs(system_config.min_value), abs(system_config.max_value))))
        self.val_zone = 2 * self.value_support + 1 # Number of categorical bins in support [-value_support, ..., +value_support]

        self.rep_net = rep_net if rep_net is not None else RepNet(system_config.repnet_input_channels, system_config.repnet_hidden_channels)
        self.dyn_net = dyn_net if dyn_net is not None else DynNet(system_config.repnet_hidden_channels, system_config.action_space_size)
        self.pol_net = pol_net if pol_net is not None else PolNet(system_config.abstract_state_size, system_config.hidden_layer_size, system_config.action_space_size)
        self.val_net = val_net if val_net is not None else ValNet(system_config.abstract_state_size, system_config.hidden_layer_size, self.val_zone)
        self.rew_net = rew_net if rew_net is not None else RewNet(system_config.repnet_hidden_channels, system_config.action_space_size, system_config.hidden_layer_size)

        self.initial_inference_net = InitialInferenceNet(self.rep_net, self.pol_net, self.val_net)
        self.recurrent_inference_net = RecurrentInferenceNet(self.dyn_net, self.pol_net, self.val_net, self.rew_net)

    # Function for initial inference of the game state, producing an abstract state, policy and value
    def initial_inference(self, game_state: torch.Tensor) -> tuple:
        abstract_state, policy, value = self.initial_inference_net(game_state)
        return abstract_state, policy, value_transform(value, self.val_zone), 0 # reward is 0 for the initial inference

    # Function for recurrent inference of the game state, producing the next abstract state, policy, value and reward
    def recurrent_inference(self, abstract_state: torch.Tensor, action: int | list | tuple | np.ndarray | torch.Tensor) -> tuple:
        next_abstract_state, policy, value, reward = self.recurrent_inference_net(abstract_state, action)
        return next_abstract_state, policy, value_transform(value, self.val_zone), reward_transform(reward)

    # Function for saving all learned parameters for later inference-only runs.
    def save_checkpoint(self, checkpoint_path: str) -> None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save({"state_dict": self.state_dict()}, checkpoint_path)

    # Class method for loading a checkpoint and creating a NetworkManager instance with the loaded parameters for inference-only runs
    @classmethod
    def load_checkpoint(cls, checkpoint_path: str, system_config: SystemConfig, map_location=None):
        network_manager = cls(system_config)
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        network_manager.load_state_dict(checkpoint["state_dict"])
        network_manager.eval()
        return network_manager