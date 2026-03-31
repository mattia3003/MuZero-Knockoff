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
    def __init__(self, min_value_range: float = 1.0):
        # Initialize with sentinel values so the range adapts to the actual values
        # seen in each MCTS tree, exactly as the MuZero pseudocode specifies.
        # With fixed [-200, 200] bounds, any value near 0 normalizes to ≈ 0.5,
        # making all actions look identical and locking entropy at ln(3).
        self.min = float('inf')
        self.max = float('-inf')
        self.min_value_range = min_value_range

    def update(self, value):
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value

    def normalize(self, value):
        # Enforce a minimum effective range equal to min_value_range.
        # Without this, tiny differences in a random network's outputs (e.g. 0.003 vs 0.004)
        # are magnified to the full [0, 1] range, making MCTS decisive about pure noise
        # from the very first game. This causes policy collapse to whichever action the
        # random weights happened to slightly prefer, before any real learning occurs.
        # Once the trained network produces value differences larger than min_value_range
        # (roughly "near a coin vs not"), the actual tree range exceeds the floor and
        # MinMax adapts normally.
        effective_range = max(self.max - self.min, self.min_value_range)
        if self.max > self.min:
            return (value - self.min) / effective_range
        else:
            return 0.5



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
        plt.xlabel("training steps", fontsize=15)
        plt.ylabel("Loss", fontsize=15)
        plt.savefig("individual_losses.png")

    def plot_total_loss(self):
        size = np.arange(len(self.total_loss))
        plt.figure()
        plt.plot(size, self.total_loss, label="Total loss", color="k")
        plt.xlabel("training steps", fontsize=15)
        plt.ylabel("Loss", fontsize=15)
        plt.savefig("total_loss.png")


# Class for plotting test performance over episodes
class PlotTestingResults():
    def __init__(self):
        pass