from globals import *

# Class for holding the system configuration parameters
class SystemConfig():
    def __init__(self):
        
        # Demonstration parameters
        self.visualize: bool = VISUALIZE
        self.plot_demo_results: bool = PLOT_DEMO_RESULTS
        self.demo_runs: int = DEMO_RUNS

        # Environment parameters
        self.environment: str = ENVIRONMENT
        self.coingame_value_diagnostic: bool = COINGAME_VALUE_DIAGNOSTIC
        self.action_space_size: int = ACTION_SPACE_SIZE
        self.grid_size: int = GRID_SIZE
        self.max_moves: int = MAX_MOVES

        # Neural network parameters
        self.repnet_input_channels: int = REPNET_INPUT_CHANNELS
        self.repnet_hidden_channels: int = REPNET_HIDDEN_CHANNELS
        self.abstract_state_size: int = ABSTRACT_STATE_SIZE
        self.hidden_layer_size: int = HIDDEN_LAYER_SIZE
        self.learning_rate: float = LEARNING_RATE
        self.batch_size: int = BATCH_SIZE
        self.training_steps: int = TRAINING_STEPS

        # MCTS parameters
        self.num_simulations: int = NUM_SIMULATIONS
        self.discount_factor: float = DISCOUNT_FACTOR
        self.dirichlet_alpha: float = DIRICHLET_ALPHA
        self.exploration_fraction: float = EXPLORATION_FRACTION
        self.min_value: int = MIN_VALUE
        self.max_value: int = MAX_VALUE
        self.min_value_range: float = MIN_VALUE_RANGE
        self.softmax_temperature: float = SOFTMAX_TEMPERATURE

        # Reinforcement learning parameters
        self.epochs: int = EPOCHS
        self.games_in_epoch: int = GAMES_IN_EPOCH
        self.buffer_size: int = BUFFER_SIZE
        self.temporal_difference_steps: int = TEMPORAL_DIFFERENCE_STEPS
        self.unrolled_steps: int = UNROLLED_STEPS

        # UCB parameters
        self.pb_c_base: int = PB_C_BASE
        self.pb_c_init: float = PB_C_INIT