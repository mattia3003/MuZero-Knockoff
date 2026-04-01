import torch
import numpy as np

from system_config import SystemConfig
from network_manager import NetworkManager
from helpers import MinMax, softmax_with_temperature

# Class for the nodes in the MCTS tree
class Node():
    def __init__(self, prior: float):
        self.prior: float = prior # The prior probability of selecting this node (from the policy network)
        self.visit_count: int = 0
        self.reward: float = 0.0
        self.value_sum: float = 0.0
        self.children: dict[int, Node] = {} # Store action -> child mapping
        self.abstract_state: torch.Tensor | None = None # Store the abstract state representation for this node
        self.expanded: bool = False

    # Function to calculate the value of the node based on the visit count and value sum
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

# Class for managing the MCTS process, including running simulations, selecting actions, expanding nodes and backpropagating values
class MCTS():
    def __init__(self, system_config: SystemConfig):
        self.num_simulations: int = system_config.num_simulations # Simulations to run for each MCTS search
        self.action_space_size: int = system_config.action_space_size # Size of the action space for the environment
        self.discount_factor: float = system_config.discount_factor # Discount factor for calculating returns during backpropagation
        self.softmax_temperature: float = system_config.softmax_temperature # Temperature parameter for softmax action selection

        self.dirichlet_alpha: float = system_config.dirichlet_alpha # Alpha parameter for Dirichlet noise
        self.exploration_fraction: float = system_config.exploration_fraction # Fraction of exploration noise to add
        
        self.ucb_c_base: int = system_config.pb_c_base # Base value for UCB calculation
        self.ucb_c_init: float = system_config.pb_c_init # Initial value for UCB calculation

    @staticmethod
    def _to_scalar(x) -> float:
        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu().reshape(-1)[0].item())
        return float(np.asarray(x).reshape(-1)[0])
    
    # Function for running the MCTS simulations starting from the root node
    # The MCTS process finds leaf nodes and expands them, then backpropagates the values up the tree
    def run_simulations(self, root: Node, network_manager: NetworkManager, minmax: MinMax) -> None:
        for _ in range(self.num_simulations):
            next_node = root
            path = [next_node]
            history = []

            while next_node.expanded:
                action, next_node = self.select_child(next_node, minmax)
                path.append(next_node)
                history.append(action)
            
            parent_node = path[-2]
            past_action = history[-1]
            
            val = self.expand_node(next_node, list(range(self.action_space_size)), network_manager, parent_node.abstract_state, past_action)
            self.backpropagate(path, val, minmax)

    # Function for selecting an action based on the visit counts of the child nodes
    # During training, the action is selected using a softmax distribution over the visit counts with a temperature parameter to encourage exploration
    # During evaluation, the action with the highest visit count is selected (temperature = 0.0)
    def select_action(self, node: Node, training: bool = True) -> int:
        actions = list(node.children.keys())
        visit_counts = [node.children[action].visit_count for action in actions]

        if training:
            temp = self.softmax_temperature
            selected_index = softmax_with_temperature(visit_counts, temp)
        else:
            selected_index = softmax_with_temperature(visit_counts, 0.0)

        return actions[selected_index]
            
    # Function for selecting a child node based on the UCB score
    # This is used during the MCTS simulations to traverse the tree and find leaf nodes for expansion
    def select_child(self, node: Node, minmax: MinMax) -> tuple[int, Node]:
        best_ucb = float('-inf')
        best_candidates = []

        for action, child in node.children.items():
            ucb_score = self.ucb(node, child, minmax)
            if ucb_score > best_ucb + 1e-12:
                best_ucb = ucb_score
                best_candidates = [(action, child)]
            elif np.isclose(ucb_score, best_ucb, rtol=1e-9, atol=1e-12):
                best_candidates.append((action, child))

        best_action, best_child = best_candidates[np.random.randint(len(best_candidates))]

        return best_action, best_child

    # Function for expanding a root node, using the initial inference from the neural network 
    # The network provides the abstract state, policy, value and reward for the root, and creates child nodes based on the legal actions and their prior probabilities from the policy
    def expand_root(self, root: Node, actions: list[int], network_manager: NetworkManager, game_state: np.ndarray) -> float:
        current_state = torch.tensor(game_state, dtype=torch.float32)
        abstract_state, policy, value, reward = network_manager.initial_inference(current_state)
        root.abstract_state = abstract_state
        root.reward = self._to_scalar(reward)

        softmax_policy = torch.nn.functional.softmax(torch.squeeze(policy), dim=-1)

        for action, prior in zip(actions, softmax_policy):
            new_child = Node(self._to_scalar(prior))
            root.children[action] = new_child
        
        root.expanded = True

        return self._to_scalar(value)

    # Function for expanding a non-root node, using the recurrent inference from the neural network
    # The network provides the next abstract state, policy, value and reward for the node based on the previous abstract state and the action taken to reach this node
    def expand_node(self, node: Node, actions: list[int], network_manager: NetworkManager, parent_abstract_state: torch.Tensor, parent_action: int) -> float:
        abstract_state, policy, value, reward = network_manager.recurrent_inference(parent_abstract_state, parent_action)
        node.abstract_state = abstract_state
        node.reward = self._to_scalar(reward)

        softmax_policy = torch.nn.functional.softmax(torch.squeeze(policy), dim=-1)

        for action, prior in zip(actions, softmax_policy):
            new_child = Node(self._to_scalar(prior))
            node.children[action] = new_child
        
        node.expanded = True

        return self._to_scalar(value)

    # Function for backpropagating the value up the tree after expanding a node
    def backpropagate(self, path: list[Node], value: float, minmax: MinMax) -> None:
        value = self._to_scalar(value)
        for node in reversed(path):
            node.value_sum += value
            node.visit_count += 1
            minmax.update(node.value())
            value = self._to_scalar(node.reward) + self.discount_factor * value

    # Function for adding Dirichlet noise described in the MuZero paper
    # Added to the node's children's priors to encourage exploration during training
    def dirichlet_noise(self, node: Node) -> None:
        actions = list(node.children.keys())
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(actions))
        exploration_fraction = self.exploration_fraction
       
        for action, noise_value in zip(actions, noise):
            node.children[action].prior = node.children[action].prior * (1 - exploration_fraction) + noise_value * exploration_fraction

    # Function described in the MuZero paper for calculating the UCB score of a child node
    # UCB is based on its value, visit count and prior probability, as well as the visit count of the parent node and the current minmax values in the tree for normalization
    def ucb(self, parent: Node, child: Node, minmax: MinMax) -> float:
        pb_c = np.log((parent.visit_count + self.ucb_c_base + 1) / self.ucb_c_base) + self.ucb_c_init
        pb_c *= np.sqrt(parent.visit_count) / (child.visit_count + 1)

        prior_score = pb_c * child.prior

        if child.visit_count > 0:
            value_score = minmax.normalize(child.reward + self.discount_factor * child.value())
        else:
            value_score = 0.0
        
        return prior_score + value_score