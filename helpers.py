import torch
import numpy as np
import matplotlib.pyplot as plt
import math

from globals import *
from environments.coin_game import CoinGame

# Function for loading the environment based on the configuration
# FUTURE ENVIRONMENTS NEEDS TO BE ADDED HERE
def load_environment(environment: str):
        if environment == 'CoinGame':
            return CoinGame(GRID_SIZE)
        else:
            raise ValueError(f"Unsupported environment: {environment}")



# --- Functions based on the original MuZero paper for value and reward transformation, softmax with temperature, and minmax class --- #


# Function to transform a categorical value distribution (logits tensor) to a scalar value based on MuZero paper invertible transform
def value_transform(value: torch.Tensor, val_zone: int) -> float:
    epsilon = 0.001
    support_half = (val_zone - 1) // 2
    support = np.arange(-support_half, support_half + 1, dtype=np.float32)

    val = torch.nn.functional.softmax(value, dim=-1)
    val = np.dot(val.detach().cpu().numpy(), support)
    val = np.sign(val) * (((np.sqrt(1 + 4 * epsilon * (np.abs(val) + 1 + epsilon)) - 1) / (2 * epsilon)) ** 2 - 1)

    return val

# Function for inverse of the value transform
def inverse_value_transform(value: torch.Tensor, val_zone: int = None) -> torch.Tensor:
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

# Function to transform a tensor reward to numpy array
def reward_transform(reward: torch.Tensor) -> np.ndarray:
    return reward.detach().cpu().numpy() # assumes reward is a tensor

# Function for scaling gradients during backpropagation to prevent exploding gradients
def scale_grad(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    return tensor * scale + tensor.detach() * (1 - scale)

# Function for applying softmax with temperature similar to MuZero paper
def softmax_with_temperature(visits: list[int], temp: float) -> int:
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
        # Initialize with sentinel values so the range adapts to the actual values seen in each MCTS tree
        self.min = float('inf')
        self.max = float('-inf')
        self.min_value_range = min_value_range

    def update(self, value: float):
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value

    def normalize(self, value: float) -> float:
        # Enforce a minimum effective range equal to min_value_range
        # This prevents random-network noise (which spans a tiny range) from being magnified to [0,1] and causing premature policy collapse before training
        effective_range = max(self.max - self.min, self.min_value_range)
        if self.max > self.min:
            return (value - self.min) / effective_range
        else:
            return 0.5



# --- Helpers for plotting training and testing data --- #


# Class for plotting training losses over training steps
class PlotTrainingResults():
    def __init__(self):
        self.policy_loss: list[float] = []
        self.value_loss: list[float] = []
        self.reward_loss: list[float] = []
        self.total_loss: list[float] = []
    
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


# Class for plotting demo performance
class PlotTestingResults():
    def __init__(self):
        self.episode_rewards: list[float] = []

    def add_result(self, total_reward: float):
        self.episode_rewards.append(total_reward)

    def plot(self):
        episodes = np.arange(1, len(self.episode_rewards) + 1)
        mean_reward = float(np.mean(self.episode_rewards))
        plt.figure()
        plt.plot(episodes, self.episode_rewards, marker='o', color='steelblue', label='Total reward')
        plt.axhline(mean_reward, color='orange', linestyle='--',
                    label=f'Mean: {mean_reward:.1f}')
        plt.xlabel('Demo run', fontsize=15)
        plt.ylabel('Total reward', fontsize=15)
        plt.title('Demo performance')
        plt.legend()
        plt.savefig('demo_results.png')
        print(f'Demo results saved to demo_results.png  (mean reward: {mean_reward:.1f})')