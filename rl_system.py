import torch
import torch.nn.functional as F
import numpy as np
import os

from system_config import SystemConfig
from network_manager import NetworkManager
from game_manager import GameManager
from mcts import Node, MCTS
from game import Game
from visualizer import Visualizer
from helpers import MinMax, PlotTrainingResults, inverse_value_transform, scale_grad


# Function for running the entire RL system
# When training a model with rl_system.py, the best checkpoint is saved whenever a new best score is achieved, 
# and the final checkpoint is saved at the end of training
def run_system():
    print("Running the RL system...")
    system_config = SystemConfig()
    network_manager = NetworkManager(system_config)
    game_manager = GameManager(system_config)
    training_data = PlotTrainingResults()

    optimizer = torch.optim.Adam(network_manager.parameters(), lr=system_config.learning_rate)

    best_eval_score = -float('inf')
    best_checkpoint_path = os.path.join("checkpoints", "best_network_manager.pt")

    for epoch in range(system_config.epochs):
        print(f"Starting epoch {epoch + 1}/{system_config.epochs}...")
        mean_reward = run_epoch(system_config, network_manager, game_manager)
        
        print("Training the neural network...")
        mean_entropy = train_network(system_config, network_manager, game_manager, optimizer, training_data)

        # Greedy eval: 3 games with no noise, temp=0. Averaging over 3 reduces spawn-luck
        # variance by ~√3 compared to a single game, giving a more reliable checkpoint signal
        print("Playing evaluation games...")
        eval_scores = [sum(play_game(system_config, network_manager, training=False).reward_history)
                       for _ in range(3)]
        eval_score = float(np.mean(eval_scores))
        print(f"Epoch {epoch + 1:2d} | train reward: {mean_reward:6.1f} | eval score: {eval_score:5.1f} "
              f"(games: {eval_scores}) | target entropy: {mean_entropy:.3f}")
        
        # Run diagnostic every 5th epoch for Coin Game values if enabled in config and environment is Coin Game 
        # This checks the predicted values for two controlled states to verify that the value network is learning meaningful spatial relationships
        if system_config.coingame_value_diagnostic and system_config.environment == 'CoinGame':
            if (epoch + 1) % 5 == 0 or epoch == 0:
                value_diagnostic(system_config, network_manager)

        # Save the best-performing checkpoint so the demo always uses the peak model
        if eval_score > best_eval_score:
            best_eval_score = eval_score
            network_manager.save_checkpoint(best_checkpoint_path)
            print(f"  New best eval score: {eval_score:.1f} — best checkpoint saved.")

        print(f"Finished epoch {epoch + 1}/{system_config.epochs}.")
    
    # Save final checkpoint at the end of training
    checkpoint_path = os.path.join("checkpoints", "network_manager.pt")
    network_manager.save_checkpoint(checkpoint_path)
    print(f"Saved final model checkpoint to {checkpoint_path}")
    print(f"Best eval score achieved: {best_eval_score:.1f} (saved to {best_checkpoint_path})")

    training_data.plot_individual_loss()
    training_data.plot_total_loss()

    print("Finished running the RL system.")


# Function for running a single epoch of the RL system
def run_epoch(system_config: SystemConfig, network_manager: NetworkManager, game_manager: GameManager) -> float:
    episode_rewards = []
    for game_num in range(system_config.games_in_epoch):
        print(f"Starting game {game_num + 1}/{system_config.games_in_epoch}...")
        game = play_game(system_config, network_manager)
        game_manager.store_game(game)
        episode_rewards.append(sum(game.reward_history))
    mean_r = np.mean(episode_rewards)
    print(f"  Episode rewards this epoch: mean={mean_r:.2f}  min={min(episode_rewards):.1f}  max={max(episode_rewards):.1f}")
    return mean_r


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
        minmax = MinMax(system_config.min_value_range)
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
            visualizer.update_grid(game.find_state(), score=sum(game.reward_history))
            visualizer.display()

    return game


# Function for training the neural network based on the collected game data
def train_network(system_config: SystemConfig, network_manager: NetworkManager, game_manager: GameManager, optimizer: torch.optim.Optimizer, training_data: PlotTrainingResults) -> float:
    entropy_log = []
    for step in range(system_config.training_steps):
        batch = game_manager.find_batch()
        step_entropy = training_cycle(system_config, network_manager, batch, optimizer, training_data, step)
        entropy_log.append(step_entropy)
    return float(np.mean(entropy_log)) if entropy_log else 0.0


# Function for running one training cycle of the neural network based on a batch of game data
def training_cycle(system_config: SystemConfig, network_manager: NetworkManager, batch: tuple, optimizer: torch.optim.Optimizer, training_data: PlotTrainingResults, step: int | None = None) -> float:
    
    def loss_function() -> tuple[torch.Tensor, float]:
        mse = torch.nn.MSELoss()

        def masked_policy_loss(policy_logits: torch.Tensor, policy_target: torch.Tensor) -> torch.Tensor:
            # Ignore absorbing-state rows where target is all zeros
            valid_mask = policy_target.sum(dim=-1) > 0.0
            if valid_mask.any():
                log_probs = F.log_softmax(policy_logits[valid_mask], dim=-1)
                return -(policy_target[valid_mask] * log_probs).sum(dim=-1).mean()
            return torch.tensor(0.0, dtype=policy_logits.dtype, device=policy_logits.device)

        (state_group, target_init_group, target_recur_group, actions_group) = batch
        loss = 0.0
        total_value_loss = 0.0
        total_reward_loss = 0.0
        total_policy_loss = 0.0

        state_group = torch.from_numpy(np.asarray(state_group, dtype=np.float32))

        abstract_state_pred, policy_pred, value_pred = network_manager.initial_inference_net(state_group)
        policy_pred_init = policy_pred  # keep reference for prediction entropy diagnostic
        target_val, _, target_pol = zip(*target_init_group)
        target_val = torch.from_numpy(np.asarray(target_val, dtype=np.float32))
        target_val = inverse_value_transform(target_val, network_manager.val_zone)

        value_loss = F.cross_entropy(value_pred, target_val)
        init_target_pol = torch.from_numpy(np.asarray(target_pol, dtype=np.float32))
        policy_loss = masked_policy_loss(policy_pred, init_target_pol)
        loss = 0.25 * value_loss + policy_loss

        total_value_loss = 0.25 * value_loss.item()
        total_policy_loss = policy_loss.item()

        entropy_values = []
        clipped_init_pol = torch.clamp(init_target_pol, min=1e-8)
        entropy_values.append(float((-clipped_init_pol * torch.log(clipped_init_pol)).sum(dim=-1).mean().item()))

        for actions_group, target_group in zip(actions_group, target_recur_group):
            target_val, target_rew, target_pol = zip(*target_group)
            abstract_state_pred, policy_pred, value_pred, reward_pred = network_manager.recurrent_inference_net(abstract_state_pred, actions_group)

            target_val = torch.from_numpy(np.asarray(target_val, dtype=np.float32))
            target_val = inverse_value_transform(target_val, network_manager.val_zone)
            target_rew = torch.from_numpy(np.asarray(target_rew, dtype=np.float32)).unsqueeze(-1)
            recur_target_pol = torch.from_numpy(np.asarray(target_pol, dtype=np.float32))

            value_loss = F.cross_entropy(value_pred, target_val)
            reward_loss = mse(reward_pred, target_rew)
            policy_loss = masked_policy_loss(policy_pred, recur_target_pol)

            loss_step = (0.25 * value_loss + reward_loss + policy_loss)
            total_value_loss += 0.25 * value_loss.item()
            total_reward_loss += reward_loss.item()
            total_policy_loss += policy_loss.item()

            valid_mask = recur_target_pol.sum(dim=-1) > 0.0
            if valid_mask.any():
                clipped_pol = torch.clamp(recur_target_pol[valid_mask], min=1e-8)
                entropy_values.append(float((-clipped_pol * torch.log(clipped_pol)).sum(dim=-1).mean().item()))

            grad_loss = scale_grad(loss_step, (1 / system_config.unrolled_steps))
            loss += grad_loss
            abstract_state_pred = scale_grad(abstract_state_pred, 0.5)  # Scale gradient by 0.5 (MuZero paper), value unchanged in forward pass

        # store results for monitoring
        training_data.total_loss.append(loss.item())
        training_data.value_loss.append(total_value_loss)
        training_data.reward_loss.append(total_reward_loss)
        training_data.policy_loss.append(total_policy_loss)

        # Diagnostic: average entropy of valid policy targets in this batch (higher = more uniform targets)
        mean_target_entropy = float(np.mean(entropy_values))

        # Policy prediction entropy: if this stays near ln(action_space_size) the policy head is not differentiating actions
        with torch.no_grad():
            init_pred_probs = F.softmax(policy_pred_init, dim=-1)
            mean_pred_entropy = float((-init_pred_probs * torch.log(init_pred_probs + 1e-8)).sum(dim=-1).mean().item())

        if step is not None and (step % 50 == 0 or step == system_config.training_steps - 1):
            print(f"  step {step + 1:3d} | target entropy: {mean_target_entropy:.3f} | pred entropy: {mean_pred_entropy:.3f}")

        return loss, mean_target_entropy
    
    optimizer.zero_grad()
    loss, mean_entropy = loss_function()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network_manager.parameters(), max_norm=5.0)
    optimizer.step()
    return mean_entropy


# NB! Only for debugging the Coin Game environment and network, not a general evaluation function.
# Function for evaluating the network during training by checking the predicted values for two controlled states, 
# one with a coin near the paddle and one with an empty grid, 
# to verify that the value network is learning meaningful spatial relationships 
# Also prints the predicted values for each action from the near-coin state to check if the dynamics network is differentiating actions
def value_diagnostic(system_config: SystemConfig, network_manager: NetworkManager):
    
    # Evaluates two controlled states after each reporting epoch to verify the value network is learning meaningful spatial relationships:
    
    #  - V(coin_near): paddle centred, one coin directly above the paddle
    #  - V(empty):     same paddle, no coins at all
    
    # If the value network is healthy, V(coin_near) should exceed V(empty) and grow larger over training
    # Also prints the one-step-ahead value predicted by DynNet+ValNet for each action from the near-coin state, which tells us whether DynNet is differentiating actions

    g = system_config.grid_size
    c = g // 2  # paddle centre column

    # State A: coin one row above the paddle centre
    state_near = np.zeros((3, g, g), dtype=np.float32)
    state_near[0, g - 1, c - 1:c + 2] = 1.0   # paddle (3 cells wide)
    state_near[1, g - 2, c]            = 1.0   # coin directly above centre

    # State B: same paddle, no coins
    state_empty = np.zeros((3, g, g), dtype=np.float32)
    state_empty[0, g - 1, c - 1:c + 2] = 1.0

    network_manager.eval()
    with torch.no_grad():
        abs_near, _, v_near, _ = network_manager.initial_inference(torch.from_numpy(state_near))
        _,        _, v_empty, _ = network_manager.initial_inference(torch.from_numpy(state_empty))
        v_near  = float(np.asarray(v_near).flat[0])
        v_empty = float(np.asarray(v_empty).flat[0])

        action_names = ['left', 'right', 'stay']
        v_next = []
        for a in range(system_config.action_space_size):
            _, _, v_a, _ = network_manager.recurrent_inference(abs_near, a)
            v_next.append(float(np.asarray(v_a).flat[0]))
    network_manager.train()

    act_str = '  '.join(
        f"V_{action_names[i]}={v_next[i]:+.3f}" for i in range(system_config.action_space_size)
    )
    print(f"  [Diag] V(coin_near)={v_near:+.3f}  V(empty)={v_empty:+.3f}  "
          f"diff={v_near - v_empty:+.3f}  |  {act_str}")
            


# Run the training system
if __name__ == "__main__":
    run_system()