# Demonstration parameters
VISUALIZE = True # Whether to visualize the environment and agent's actions
#DEMO_RUNS = 5 # Number of demonstration runs to perform (for plotting results, etc.)

# Environment parameters
ENVIRONMENT = 'CoinGame' # Choice of environment to simulate ('CoinGame', ...)
ACTION_SPACE_SIZE = 3 # Number of possible actions (['CoinGame' = 3: left, right, stay], ...)
GRID_SIZE = 10 # Size of the grid for the environment (GRID_SIZE x GRID_SIZE)
MAX_MOVES = 200 # Maximum number of moves per episode before termination (if not terminated by other conditions) 
                #(this is environment-specific and can be adjusted based on the complexity of the environment)
                #('CoinGame' = 200, ...)

# neural network parameters
REPNET_INPUT_CHANNELS = 3  # Channels in the raw game state fed into RepNet (paddle, coin, bomb)
REPNET_HIDDEN_CHANNELS = 8   # Number of feature-map channels in RepNet's output (the abstract/hidden state)
ABSTRACT_STATE_SIZE = REPNET_HIDDEN_CHANNELS * GRID_SIZE * GRID_SIZE  # Flat size of the abstract state (hidden_channels x H x W)
HIDDEN_LAYER_SIZE = 128 # Size of the hidden layer in the neural networks
LEARNING_RATE = 0.001 # Learning rate for the neural network
BATCH_SIZE = 32 # Batch size for training the neural network
TRAINING_STEPS = 160 # Number of training steps to perform during each training session for the neural network
                     # Self-play dominates wall time; extra gradient steps are nearly free by comparison.

# MCTS parameters
NUM_SIMULATIONS = 50 # Number of simulations to run for each move in MCTS
DISCOUNT_FACTOR = 0.99 # Discount factor for future rewards in MCTS
DIRICHLET_ALPHA = 0.25 # Alpha parameter for Dirichlet noise in MCTS (used to encourage exploration)
EXPLORATION_FRACTION = 0.25 # Fraction of prior replaced by Dirichlet noise during self-play.
MIN_VALUE = -200 # Minimum value for current tree (environment-specific)
MAX_VALUE = 200 # Maximum value for current tree (environment-specific)
MIN_VALUE_RANGE = 1.0 # Minimum effective range for MinMax normalisation in MCTS.
                      # Prevents random-network noise (which spans a tiny range) from being
                      # magnified to [0,1] and causing premature policy collapse before training.
                      # Set this to the scale of one meaningful reward event in your environment.
                      # CoinGame: coin_reward=1 → 1.0. Atari (clipped rewards): 1.0.
                      # Environments with larger reward units should increase this proportionally.
SOFTMAX_TEMPERATURE = 0.5 # Temperature for action selection from MCTS visit counts during self-play.
                          # Demo/evaluation uses deterministic selection (argmax) via play_game(training=False).

# Reinforcement learning parameters
EPOCHS = 40 # Number of epochs to train the agent
GAMES_IN_EPOCH = 30 # Number of games to play in each epoch for training the agent
BUFFER_SIZE = 1000 # Size of the replay buffer for storing past experiences
TEMPORAL_DIFFERENCE_STEPS = 10 # Number of steps to look ahead for temporal difference learning (TD(lambda))
UNROLLED_STEPS = 3 # Number of steps to unroll the model during training

# UCB parameters
PB_C_BASE = 19652 # Base constant for calculating the exploration term in the UCB formula
PB_C_INIT = 1.25 # Initial constant for calculating the exploration term in the UCB formula