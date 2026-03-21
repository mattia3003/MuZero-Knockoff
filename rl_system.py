import torch
import torch.nn.functional as F
import numpy as np
import os

import matplotlib.pyplot as plt

from system_config import SystemConfig
from network_manager import NetworkManager
from game_manager import GameManager
from mcts import Node, MCTS
from game import Game
from visualizer import Visualizer
from helpers import MinMax, PlotTrainingResults, inverse_value_transform, abstract_state_action_merge, scale_grad

# Function for running the entire RL system
def run_system():
    print("Running the RL system...")
    system_config = SystemConfig()
    network_manager = NetworkManager(system_config)
    game_manager = GameManager(system_config)
    training_data = PlotTrainingResults()

    optimizer = torch.optim.Adam(network_manager.parameters(), lr=system_config.learning_rate)

    for epoch in range(system_config.epochs):
        print(f"Starting epoch {epoch + 1}/{system_config.epochs}...")
        run_epoch(system_config, network_manager, game_manager)
        
        print("Training the neural network...")
        train_network(system_config, network_manager, game_manager, optimizer, training_data)
        print(f"Finished training the neural network for epoch {epoch + 1}/{system_config.epochs}.")
        print(f"Finished epoch {epoch + 1}/{system_config.epochs}.")
    
    checkpoint_path = os.path.join("checkpoints", "network_manager.pt")
    network_manager.save_checkpoint(checkpoint_path)
    print(f"Saved model checkpoint to {checkpoint_path}")

    training_data.plot_individual_loss()
    training_data.plot_total_loss()

    print("Finished running the RL system.")


# Function for running a single epoch of the RL system
def run_epoch(system_config: SystemConfig, network_manager: NetworkManager, game_manager: GameManager):
    for game in range(system_config.games_in_epoch):
        print(f"Starting game {game + 1}/{system_config.games_in_epoch}...")
        game = play_game(system_config, network_manager)
        game_manager.store_game(game)


# Function for playing a single game and returning the game data for training
def play_game(system_config: SystemConfig, network_manager: NetworkManager, visualizer: Visualizer = None, training: bool = True) -> Game:
    print("Playing a game...")
    game = Game(system_config)
    mcts = MCTS(system_config)
    max_moves = system_config.max_moves

    if system_config.visualize and visualizer is not None:
        visualizer.create_grid()
        visualizer.update_grid(game.find_state())
        visualizer.display()

    while not game.terminal() and len(game.action_history) < max_moves:
        minmax = MinMax()
        start_node = Node(0)
        game_state = game.find_state()
        
        val = mcts.expand_root(start_node, list(range(system_config.action_space_size)), network_manager, game_state)
        mcts.backpropagate([start_node], val, minmax)

        if training:
            mcts.dirichlet_noise(start_node)

        mcts.run_simulations(start_node, network_manager, minmax)
        
        action = mcts.select_action(start_node, training=training)
        
        game.take_action(action)
        game.save_node_data(start_node)

        if system_config.visualize and visualizer is not None:
            visualizer.update_grid(game.find_state())
            visualizer.display()

    return game


# Function for training the neural network based on the collected game data
def train_network(system_config: SystemConfig, network_manager: NetworkManager, game_manager: GameManager, optimizer: torch.optim.Optimizer, training_data: PlotTrainingResults):
    for _ in range(system_config.training_steps):
        batch = game_manager.find_batch()
        training_cycle(system_config, network_manager, batch, optimizer, training_data)


# Function for running one training cycle of the neural network based on a batch of game data
def training_cycle(system_config: SystemConfig, network_manager: NetworkManager, batch, optimizer: torch.optim.Optimizer, training_data: PlotTrainingResults):
    
    def loss_function():
        mse = torch.nn.MSELoss()
        (state_group, target_init_group, target_recur_group, actions_group) = batch
        loss = 0.0
        total_value_loss = 0.0
        total_reward_loss = 0.0
        total_policy_loss = 0.0

        state_group = torch.from_numpy(np.asarray(state_group, dtype=np.float32))

        abstract_state_pred, policy_pred, value_pred = network_manager.initial_inference_net(state_group)
        target_val, _, target_pol = zip(*target_init_group)
        target_val = torch.from_numpy(np.asarray(target_val, dtype=np.float32))
        target_val = inverse_value_transform(target_val, network_manager.val_zone)

        value_loss = F.cross_entropy(value_pred, target_val)
        target_pol = torch.from_numpy(np.asarray(target_pol, dtype=np.float32))
        policy_loss = F.cross_entropy(policy_pred, target_pol)
        loss = 0.25 * value_loss + policy_loss

        total_value_loss = 0.25 * value_loss.item()
        total_policy_loss = policy_loss.item()

        for actions_group, target_group in zip(actions_group, target_recur_group):
            target_val, target_rew, target_pol = zip(*target_group)
            abstract_state_action = abstract_state_action_merge(abstract_state_pred, actions_group)
            abstract_state_pred, policy_pred, value_pred, reward_pred = network_manager.recurrent_inference_net(abstract_state_action)

            target_val = torch.from_numpy(np.asarray(target_val, dtype=np.float32))
            target_val = inverse_value_transform(target_val, network_manager.val_zone)
            target_rew = torch.from_numpy(np.asarray(target_rew, dtype=np.float32)).unsqueeze(-1)
            target_pol = torch.from_numpy(np.asarray(target_pol, dtype=np.float32))

            value_loss = F.cross_entropy(value_pred, target_val)
            reward_loss = mse(reward_pred, target_rew)
            policy_loss = F.cross_entropy(policy_pred, target_pol)

            loss_step = (0.25 * value_loss + reward_loss + policy_loss)
            total_value_loss += 0.25 * value_loss.item()
            total_reward_loss += reward_loss.item()
            total_policy_loss += policy_loss.item()

            grad_loss = scale_grad(loss_step, (1 / system_config.unrolled_steps))
            loss += grad_loss
            abstract_state_pred = scale_grad(abstract_state_pred, 0.5)  # Scale gradient by 0.5 (MuZero paper), value unchanged in forward pass

        # store results for monitoring
        training_data.total_loss.append(loss.item())
        training_data.value_loss.append(total_value_loss)
        training_data.reward_loss.append(total_reward_loss)
        training_data.policy_loss.append(total_policy_loss)

        return loss
    
    optimizer.zero_grad()
    loss = loss_function()
    loss.backward()
    optimizer.step()
            


# Run the training system
if __name__ == "__main__":
    run_system()