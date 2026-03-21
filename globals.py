# Demonstration parameters
VISUALIZE = True # Whether to visualize the environment and agent's actions

# Environment parameters
ENVIRONMENT = 'CoinGame' # Choice of environment to simulate ('CoinGame', ...)
ACTION_SPACE_SIZE = 3 # Number of possible actions (['CoinGame' = 3: left, right, stay], ...)
GRID_SIZE = 10 # Size of the grid for the environment (GRID_SIZE x GRID_SIZE)
MAX_MOVES = 200 # Maximum number of moves per episode before termination (if not terminated by other conditions) 
                #(this is environment-specific and can be adjusted based on the complexity of the environment)
                #('CoinGame' = 200, ...)
SINGLE_PLAYER = True # Whether the environment is single-player or multi-player (True for single-player, False for multi-player)

# neural network parameters
REPNET_INPUT_CHANNELS = 1  # Channels in the raw game state fed into RepNet (1 for a single integer-valued grid)
REPNET_HIDDEN_CHANNELS = 32  # Number of feature-map channels in RepNet's output (the abstract/hidden state)
ABSTRACT_STATE_SIZE = REPNET_HIDDEN_CHANNELS * GRID_SIZE * GRID_SIZE  # Flat size of the abstract state (hidden_channels x H x W)
ABSTRACT_ACTION_INPUT_SIZE = ABSTRACT_STATE_SIZE + ACTION_SPACE_SIZE  # Input size for DynNet/RewNet (abstract state + one-hot action)
HIDDEN_LAYER_SIZE = 64 # Size of the hidden layer in the neural networks
LEARNING_RATE = 0.001 # Learning rate for the neural network
BATCH_SIZE = 32 # Batch size for training the neural network
TRAINING_STEPS = 40 # Number of training steps to perform during each training session for the neural network

# MCTS parameters
NUM_SIMULATIONS = 50 # Number of simulations to run for each move in MCTS
DISCOUNT_FACTOR = 0.99 # Discount factor for future rewards in MCTS
DIRICHLET_ALPHA = 0.25 # Alpha parameter for Dirichlet noise in MCTS (used to encourage exploration)
EXPLORATION_FRACTION = 0.25 # Fraction of signal that is noise (rest is the actual policy) in MCTS
MIN_VALUE = -200 # Minimum value for current tree (environment-specific)
MAX_VALUE = 200 # Maximum value for current tree (environment-specific)
SOFTMAX_TEMPERATURE = 1.0 # Temperature parameter for softmax action selection in MCTS during training (higher values lead to more exploration).
                          # Demo/evaluation uses deterministic action selection (argmax) via play_game(training=False).

# Reinforcement learning parameters
EPOCHS = 20 # Number of epochs to train the agent
GAMES_IN_EPOCH = 30 # Number of games to play in each epoch for training the agent
BUFFER_SIZE = 1000 # Size of the replay buffer for storing past experiences
TEMPORAL_DIFFERENCE_STEPS = 10 # Number of steps to look ahead for temporal difference learning (TD(lambda))
UNROLLED_STEPS = 5 # Number of steps to unroll the model during training

# UCB parameters
PB_C_BASE = 19652 # Base constant for calculating the exploration term in the UCB formula
PB_C_INIT = 1.25 # Initial constant for calculating the exploration term in the UCB formula