import numpy as np

from helpers import load_environment
from system_config import SystemConfig
from mcts import Node

# Class for managing the game state, action history, reward history and training target creation based on the MuZero algorithm
class Game():
    def __init__(self, system_config: SystemConfig):
        self.environment = load_environment(system_config.environment) # Environment to be simulated
        self.action_space_size: int = system_config.action_space_size # Size of the action space for the environment
        self.discount_factor: float = system_config.discount_factor # Discount factor for calculating returns
        self.action_history: list[int] = [] # Store the history of actions taken in the current episode
        self.reward_history: list[float] = [] # Store the history of rewards collected in the current episode
        self.state_history: list[np.ndarray] = [] # Store the history of states visited in the current episode

        self.root_values: list[float] = [] # Store the values of the root node for each step in the episode (for training the value network)
        self.child_visits: list[np.ndarray] = [] # Store the visit counts of the child nodes for each step in the episode (for training the policy network)
    
    # function for taking an action in the environment
    def take_action(self, action: int) -> None:
        # Store a snapshot, not a reference to the mutable environment array.
        self.state_history.append(np.array(self.find_state(), copy=True))  # Save state BEFORE action so state_history[i] aligns with child_visits[i]
        collected_reward = self.environment.take_action(action)
        self.action_history.append(action)
        self.reward_history.append(collected_reward)

    # function for checking if the episode has terminated
    def terminal(self) -> bool:
        return self.environment.terminal()

    # function for returning the legal actions for the current state
    def legal_actions(self) -> list[int]:
        return self.environment.legal_actions()
    
    # function for finding the state representation for a given state index
    def find_state(self) -> np.ndarray:
        return self.environment.find_state()
    
    # Function for saving the node data after each action taken based on MCTS, for training the neural network
    def save_node_data(self, node: Node) -> None:
        total_visits = sum(child.visit_count for child in node.children.values())
        visit_counts = np.array([node.children[action].visit_count if action in node.children else 0 for action in range(self.action_space_size)])
        self.child_visits.append(visit_counts / total_visits if total_visits > 0 else visit_counts)
        self.root_values.append(node.value())

    # Function for creating the training target for the neural network based on the game data
    # Based on the MuZero paper, the target consists of the value, reward and policy for each step in the unroll, calculated based on the root values and rewards collected in the episode
    def make_training_target(self, state_index: int, num_unroll_steps: int, td_steps: int) -> tuple[list[tuple[float, float, np.ndarray]], list[int]]: # returns a tuple of (value, reward, policy) tuples and list of actions for each step in the unroll
        targets = [] # (value, reward, policy) tuples for each step in the unroll
        actions = [] # actions taken at each step in the unroll
        for index in range(state_index, state_index + num_unroll_steps + 1):
            bootstrap_index = index + td_steps
            
            # If the current index is within the temporal difference steps distance, apply bootstrapping
            if bootstrap_index < len(self.root_values):
                value = self.root_values[bootstrap_index] * (self.discount_factor ** td_steps)
            else:
                value = 0.0
            
            # Add the rewards collected in the episode to the value, discounted by the appropriate factor
            for i, reward in enumerate(self.reward_history[index:bootstrap_index]):
                value += reward * (self.discount_factor ** i)
            
            # Use the previous reward for the reward target, or 0 if the state is after the end of the episode
            if index > 0 and index <= len(self.reward_history):
                prev_reward = self.reward_history[index - 1]
            else:
                prev_reward = 0.0

            # Use the visit counts of the child nodes for the policy target
            # If the state index is beyond the end of the episode, MuZero creates an 'absorbing state'
            if index < len(self.root_values):
                targets.append((value, prev_reward, self.child_visits[index]))
                actions.append(self.action_history[index])
            else:
                # For absorbing states, do not force a uniform policy target.
                # A zero-vector target is later masked out of policy loss.
                targets.append((0.0, prev_reward, np.zeros(self.action_space_size, dtype=np.float32)))
                actions.append(np.random.choice(self.legal_actions()))
        
        return targets, actions