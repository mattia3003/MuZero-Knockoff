import os
import torch
import numpy as np

from game import Game
from visualizer import Visualizer
from network_manager import NetworkManager
from system_config import SystemConfig
from rl_system import play_game

def main():
    system_config = SystemConfig()
    network_manager = NetworkManager(system_config)
    visualizer = Visualizer(system_config.grid_size)
    visualizer.create_grid()

    checkpoint_path = os.path.join("checkpoints", "network_manager.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}. Run rl_system.py first to train and save a model."
        )

    network_manager = NetworkManager.load_checkpoint(
        checkpoint_path,
        system_config,
        map_location=torch.device("cpu")
    )

    game = play_game(system_config, network_manager, visualizer, training=False)

    total_reward = sum(game.reward_history)
    print(f"Demo run complete. Steps: {len(game.action_history)}, total reward: {total_reward}")


if __name__ == "__main__":
    main()