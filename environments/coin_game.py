import numpy as np

# Grid notation:
# 0 = empty
# 3 = coin marker on grid (reward defined by self.coin_reward)
# -5 = bomb marker on grid (penalty defined by self.bomb_penalty)
# 1 = paddle (agent) 

# NB! Current implementation have bombs turned off
# To add bombs, set self.coin_spawn_probability < 1.0
# A new model will have to be trained if bombs are introduced

# Class for the Coin Game environment
class CoinGame():
    def __init__(self, grid_size: int, grid_state: np.ndarray = None):
        self.grid_size: int = grid_size
        # Curriculum-friendly spawn process: at most one object appears per step.
        self.spawn_probability: float = 0.4   # enough coins that staying-still is clearly suboptimal vs tracking them
        self.coin_spawn_probability: float = 1.0  # coins only for now: bombs add conflicting gradients that prevent policy learning
                                           # lowering the coin spawn probability will reintroduce bombs

        self.coin_reward: int = 1
        self.bomb_penalty: int = -2

        # End episodes that become clearly bad to improve learning signal.
        self.termination_reward_threshold: int = -20
        self.cumulative_reward: int = 0
        self.done: bool = False

        if grid_state is None:
            self.grid_state = np.zeros((grid_size, grid_size), dtype=int)
            self.paddle_center = self.grid_size // 2
            self._place_paddle(self.paddle_center)
        else:
            self.grid_state = grid_state
            paddle_columns = np.where(self.grid_state[self.grid_size - 1] == 1)[0]
            if paddle_columns.size > 0:
                self.paddle_center = int(np.round(np.mean(paddle_columns)))
            else:
                self.paddle_center = self.grid_size // 2

    # Function for placing the paddle at the specified center column
    def _place_paddle(self, center_column: int):
        bottom_row = self.grid_size - 1
        self.grid_state[bottom_row] = 0
        self.grid_state[bottom_row, center_column - 1:center_column + 2] = 1
    
    # Function for taking an action in the environment
    def take_action(self, action: int) -> int:
        reward = self.update_state(action)
        self.cumulative_reward += reward
        if self.cumulative_reward <= self.termination_reward_threshold:
            self.done = True
        #print(f"Action taken: {action}")
        #print(f"reward collected: {reward}") 
        return reward
    
    # Function to check if the episode has terminated
    def terminal(self) -> bool:
        return self.done

    # Function to return the legal actions for the current state
    def legal_actions(self) -> list[int]:
        # this is always the same for this environment
        # 0 = left, 1 = right, 2 = stay
        return [0, 1, 2]

    # Function to create a channelized state representation for the network.
    # Channel order: 0 = paddle, 1 = coin, 2 = bomb.
    def find_state(self) -> np.ndarray:
        state = np.zeros((3, self.grid_size, self.grid_size), dtype=np.float32)
        state[0] = (self.grid_state == 1).astype(np.float32)
        state[1] = (self.grid_state == 3).astype(np.float32)
        state[2] = (self.grid_state == -5).astype(np.float32)
        return state
    
    # Function to update the grid state based on the current state of the game
    def update_state(self, action: int) -> int:
        reward = 0

        # Move agent based on the action taken
        if action == 0: # left
            # Clamp at the edge instead of wrapping around.
            self.paddle_center = max(1, self.paddle_center - 1)
            self._place_paddle(self.paddle_center)
        elif action == 1: # right
            # Clamp at the edge instead of wrapping around.
            self.paddle_center = min(self.grid_size - 2, self.paddle_center + 1)
            self._place_paddle(self.paddle_center)
        elif action == 2: # stay
            pass
            
        # Check for coin collection or bomb collection
        for x in range(self.grid_size):
            if self.grid_state[self.grid_size - 1, x] == 1: # if there is a part of the paddle at this position
                if self.grid_state[self.grid_size - 2, x] == 3: # if there is a coin above the paddle
                    reward += self.coin_reward # collect the coin and add the reward
                    self.grid_state[self.grid_size - 2, x] = 0 # remove the coin from the grid
                elif self.grid_state[self.grid_size - 2, x] == -5: # if there is a bomb above the paddle
                    reward += self.bomb_penalty # collect the bomb and add the penalty
                    self.grid_state[self.grid_size - 2, x] = 0 # remove the bomb from the grid
        
        # Move all coins and bombs down by one cell except for the bottom row
        # Since np.roll wraps around, we need to set the top row to 0 after rolling to prevent coins and bombs from reappearing at the top after being rolled down
        self.grid_state[:-1] = np.roll(self.grid_state[:-1], shift=1, axis=0)
        self.grid_state[0] = 0

        # Spawn at most one object per step to reduce transition noise.
        if np.random.rand() < self.spawn_probability:
            spawn_column = np.random.randint(0, self.grid_size)
            if np.random.rand() < self.coin_spawn_probability:
                self.grid_state[0, spawn_column] = 3
            else:
                self.grid_state[0, spawn_column] = -5

        return reward
    
    # Function to place a coin at the specified position
    def place_coin(self, x: int, y: int):
        self.grid_state[x, y] = 3
    
    # Function to place a bomb at the specified position
    def place_bomb(self, x: int, y: int):
        self.grid_state[x, y] = -5


# Test code for the CoinGame environment
if __name__ == "__main__":
    #Init the game with a grid size of 10
    grid_size = 10
    game = CoinGame(grid_size)

    # Place some coins and bombs for testing
    game.place_coin(0, 0)
    game.place_coin(8, 1)
    game.place_coin(4, 4)
    game.place_bomb(3, 3)


    # Take some actions and print the state
    print("Initial state:")
    print(game.grid_state)

    actions = [0, 0, 2, 1, 1]  # left, left, stay, right, right
    for action in actions:
        reward = game.take_action(action)
        print(f"State after action {action}:")
        print(game.grid_state)