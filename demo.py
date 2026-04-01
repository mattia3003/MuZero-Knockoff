import os

from visualizer import Visualizer
from network_manager import NetworkManager
from system_config import SystemConfig
from helpers import PlotTestingResults
from rl_system import play_game

# Function for loading the best available checkpoint, falling back to the final one if the best is not found
# When training a model with rl_system.py, the best checkpoint is saved whenever a new best score is achieved, and the final checkpoint is saved at the end of training
# If neither checkpoint is found, an error is raised
# You can manually change which model checkpoint to load
def _load_network(system_config: SystemConfig) -> NetworkManager:
    best_checkpoint_path = os.path.join("checkpoints", "second_40epoch_50sims_160ts_0.001lr_150bs_network_manager.pt")
    final_checkpoint_path = os.path.join("checkpoints", "first_40epoch_50sims_160ts_0.001lr_150bs_network_manager.pt")
    if os.path.exists(best_checkpoint_path):
        checkpoint_path = best_checkpoint_path
        print(f"Loading best checkpoint: {checkpoint_path}")
    elif os.path.exists(final_checkpoint_path):
        checkpoint_path = final_checkpoint_path
        print(f"Loading final checkpoint: {checkpoint_path}")
    else:
        raise FileNotFoundError(
            "No checkpoint found. Run rl_system.py first to train and save a model."
        )
    return NetworkManager.load_checkpoint(checkpoint_path, system_config)

# Function for running the demo
# IF YOU WANT TO PLOT MODEL RESULTS OVER X GAMES: Change Globals.py 'PLOT_DEMO_RESULTS = True', 'VISUALIZE = False' and 'DEMO_RUNS = X'
# IF YOU WANT TO VISUALISE A SINGLE DEMO RUN: Change Globals.py 'PLOT_DEMO_RESULTS = False' and 'VISUALIZE = True' ()'DEMO_RUNS does not matter)
def main():
    system_config = SystemConfig()
    network_manager = _load_network(system_config)

    if system_config.plot_demo_results:
        # Run multiple games without visualisation and plot the score distribution.
        plot_data = PlotTestingResults()
        for run in range(1, system_config.demo_runs + 1):
            game = play_game(system_config, network_manager, training=False)
            total_reward = sum(game.reward_history)
            plot_data.add_result(total_reward)
            print(f"Run {run}/{system_config.demo_runs}: steps={len(game.action_history)}, reward={total_reward}")
        plot_data.plot()
    else:
        # Single visualised run.
        visualizer = Visualizer(system_config.grid_size)
        visualizer.create_grid()
        game = play_game(system_config, network_manager, visualizer, training=False)
        total_reward = sum(game.reward_history)
        print(f"Demo run complete. Steps: {len(game.action_history)}, total reward: {total_reward}")


if __name__ == "__main__":
    main()