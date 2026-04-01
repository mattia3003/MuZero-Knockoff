import random
from system_config import SystemConfig
from game import Game

# Class for managing the replay buffer of completed games and sampling batches of game data for training the neural network
class GameManager():
    def __init__(self, system_config: SystemConfig):
        self.batch_size: int = system_config.batch_size
        self.buffer_size: int = system_config.buffer_size
        self.unrolled_steps: int = system_config.unrolled_steps
        self.temporal_difference_steps: int = system_config.temporal_difference_steps
        self.played_games: list[Game] = []

    # Function for storing a completed game in the replay buffer for training the neural network
    def store_game(self, game: Game) -> None:
        if len(self.played_games) >= self.buffer_size:
            self.played_games.pop(0)
        self.played_games.append(game)
    
    # Function for randomly sampling a position from a game
    def find_position(self, game: Game) -> int:
        position_index = random.randint(0, len(game.reward_history) - self.temporal_difference_steps)
        return position_index

    # Function for randomly sampling a game from the replay buffer for training the neural network
    def find_game(self) -> Game:
        game = random.choice(self.played_games)
        return game
    
    # Function for randomly sampling a batch of games from the replay buffer for training the neural network
    def find_batch(self) -> tuple:
        batch = []
        games = [self.find_game() for _ in range(self.batch_size)]
        game_positions = [self.find_position(game) for game in games]

        # Making training targets for each game and position, and adding them to the batch
        for game, position in zip(games, game_positions):
            targets, actions = game.make_training_target(position, self.unrolled_steps, self.temporal_difference_steps)
            batch.append((game.state_history[position], targets, actions))

        # Unzipping the batch into separate groups for states, targets and actions
        # Separating the initial targets from the recurrent targets for easier processing in the training loop
        state_group, targets_group, actions_group = zip(*batch)
        actions_group = list(zip(*actions_group))
        target_init_group, *target_recur_group = zip(*targets_group)

        return (state_group, target_init_group, target_recur_group, actions_group)