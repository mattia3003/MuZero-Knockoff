from globals import *
import torch
import numpy as np
import matplotlib.pyplot as plt
import math

from environments.coin_game import CoinGame

# Function for loading the environment based on the configuration
# Future environments need to be added here
def load_environment(environment: str):
        if environment == 'CoinGame':
            return CoinGame(GRID_SIZE)
        else:
            raise ValueError(f"Unsupported environment: {environment}")


# Function for scaling gradients during backpropagation to prevent exploding gradients
def scale_grad(tensor, scale):
    return tensor * scale + tensor.detach() * (1 - scale)

# Function for combining abstract state and action into a single input.
# abstract_state is (batch, hidden_channels, H, W); it is flattened to (batch, ABSTRACT_STATE_SIZE)
# before being concatenated with the one-hot action to produce (batch, ABSTRACT_ACTION_INPUT_SIZE).
def abstract_state_action_merge(abstract_state: torch.Tensor, action: int) -> torch.Tensor:
    flat_state = abstract_state.flatten(start_dim=1)  # (batch, hidden_channels * H * W)

    if not isinstance(action, torch.Tensor):
        action = torch.tensor(action, device=flat_state.device)
    else:
        action = action.to(flat_state.device)

    action = action.long()

    # Support both scalar action (single unroll step in MCTS) and batched actions (training).
    if action.dim() == 0:
        action_one_hot = torch.nn.functional.one_hot(
            action, num_classes=ACTION_SPACE_SIZE
        ).float().unsqueeze(0).expand(flat_state.size(0), -1)
    elif action.dim() == 1:
        if action.size(0) != flat_state.size(0):
            raise ValueError(
                f"Action batch size ({action.size(0)}) must match state batch size ({flat_state.size(0)})."
            )
        action_one_hot = torch.nn.functional.one_hot(
            action, num_classes=ACTION_SPACE_SIZE
        ).float()
    else:
        raise ValueError(f"Unsupported action shape: {tuple(action.shape)}")

    return torch.cat((flat_state, action_one_hot), dim=-1)  # (batch, ABSTRACT_ACTION_INPUT_SIZE)



# --- Functions from the original MuZero paper for value and reward transformation, softmax with temperature, and minmax class --- #

# Function to transform a tensor value to scalar value based on MuZero paper invertible transform
def value_transform(value, val_zone):
    epsilon = 0.001
    support_half = (val_zone - 1) // 2
    support = np.arange(-support_half, support_half + 1, dtype=np.float32)

    val = torch.nn.functional.softmax(value, dim=-1)
    val = np.dot(val.detach().cpu().numpy(), support)
    val = np.sign(val) * (((np.sqrt(1 + 4 * epsilon * (np.abs(val) + 1 + epsilon)) - 1) / (2 * epsilon)) ** 2 - 1)

    return val

# Function for inverse of the value transform
def inverse_value_transform(value, val_zone: int = None):
    epsilon = 0.001

    # Default to symmetric support used by the network manager.
    if val_zone is None:
        support_half = math.ceil(math.sqrt(max(abs(MIN_VALUE), abs(MAX_VALUE))))
        val_zone = 2 * support_half + 1

    support_half = (val_zone - 1) // 2

    if not isinstance(value, torch.Tensor):
        value = torch.tensor(value, dtype=torch.float32)
    else:
        value = value.float()

    # MuZero scalar transform before projecting to categorical support.
    transformed = torch.sign(value) * (torch.sqrt(torch.abs(value) + 1.0) - 1.0) + epsilon * value
    transformed = torch.clamp(transformed, float(-support_half), float(support_half))
    transformed = transformed + float(support_half)

    lower = torch.floor(transformed).long()
    upper = torch.ceil(transformed).long()

    upper_prob = transformed - lower.float()
    lower_prob = 1.0 - upper_prob

    target = torch.zeros(*transformed.shape, val_zone, dtype=transformed.dtype, device=transformed.device)
    target.scatter_add_(-1, lower.unsqueeze(-1), lower_prob.unsqueeze(-1))
    target.scatter_add_(-1, upper.unsqueeze(-1), upper_prob.unsqueeze(-1))

    return target

# Function to transform a tensor reward to numpy 
def reward_transform(reward):
    return reward.detach().cpu().numpy() # assumes reward is a tensor

# Function for applying softmax with temperature similar to MuZero paper
def softmax_with_temperature(visits, temp):
    visits_arr = np.asarray(visits, dtype=np.float64).reshape(-1)

    if visits_arr.size == 0:
        raise ValueError("Cannot sample action from empty visit counts.")
    if temp < 0.0:
        raise ValueError("Temperature must be non-negative.")

    if temp == 0.0:
        max_visit = np.max(visits_arr)
        max_indices = np.flatnonzero(np.isclose(visits_arr, max_visit))
        return int(np.random.choice(max_indices))

    numerator = np.power(visits_arr, 1.0 / temp)
    denominator = np.sum(numerator)

    if denominator <= 0.0 or not np.isfinite(denominator):
        probabilities = np.full(visits_arr.shape[0], 1.0 / visits_arr.shape[0], dtype=np.float64)
    else:
        probabilities = numerator / denominator

    return int(np.random.choice(np.arange(visits_arr.shape[0]), p=probabilities))


# Class for storing current minimal and maximal value in a search tree
class MinMax():
    def __init__(self):
        self.min = MIN_VALUE
        self.max = MAX_VALUE

    def update(self, value):
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value

    def normalize(self, value):
        if self.max > self.min:
            return (value - self.min) / (self.max - self.min)
        else:
            return 0.5 # If all values are the same, return a neutral normalized value



# --- Helpers for plotting training and testing data --- #

# Class for plotting training losses over episodes
class PlotTrainingResults():
    def __init__(self):
        self.policy_loss = []
        self.value_loss = []
        self.reward_loss = []
        self.total_loss = []
    
    def plot_individual_loss(self):
        size = np.arange(len(self.total_loss))
        plt.figure()
        plt.plot(size, self.policy_loss, label="Policy loss", color="r")
        plt.plot(size, self.value_loss, label="Value loss", color="g")
        plt.plot(size, self.reward_loss, label="Reward loss", color="b")
        plt.xlabel("Episode", fontsize=15)
        plt.ylabel("Loss", fontsize=15)
        plt.savefig("individual_losses.png")

    def plot_total_loss(self):
        size = np.arange(len(self.total_loss))
        plt.figure()
        plt.plot(size, self.total_loss, label="Total loss", color="k")
        plt.xlabel("Episode", fontsize=15)
        plt.ylabel("Loss", fontsize=15)
        plt.savefig("total_loss.png")


# Class for plotting test performance over episodes
class PlotTestingResults():
    def __init__(self):
        pass