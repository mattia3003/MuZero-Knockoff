import numpy as np

# Grid notation:
# 0 = empty
# 3 = coin (corresponds to reward for collecting the coin)
# -5 = bomb (corresponds to penalty for collecting the bomb)
# 1 = paddle (agent) 

class CoinGame():
    def __init__(self, grid_size: int, grid_state: np.ndarray = None):
        self.grid_size = grid_size
        self.coin_rate = 0.1
        self.bomb_rate = 0.05

        if grid_state is None:
            self.grid_state = np.zeros((grid_size, grid_size), dtype=int)

            # Place the paddle at the bottom center of the grid
            self.grid_state[self.grid_size - 1, self.grid_size // 2] = 1
            self.grid_state[self.grid_size - 1, self.grid_size // 2 - 1] = 1
            self.grid_state[self.grid_size - 1, self.grid_size // 2 + 1] = 1
        else:
            self.grid_state = grid_state
    
    # Function for taking an action in the environment
    def take_action(self, action: int) -> int:
        reward = self.update_state(action)
        #print(f"Action taken: {action}")
        #print(f"reward collected: {reward}") 
        return reward
    
    # Function to check if the episode has terminated
    def terminal(self) -> bool:
        return False

    # Function to return the legal actions for the current state
    def legal_actions(self) -> list[int]:
        # this is always the same for this environment
        # 0 = left, 1 = right, 2 = stay
        return [0, 1, 2]

    # Function to create an image representation of the current state
    def find_state(self) -> np.ndarray:
        return self.grid_state
    
    # Function to update the grid state based on the current state of the game
    def update_state(self, action: int) -> int:
        reward = 0

        # Move agent based on the action taken
        if action == 0: # left
            # Move the paddle left
            self.grid_state[self.grid_size - 1] = np.roll(self.grid_state[self.grid_size - 1], shift=-1)
        elif action == 1: # right
            # Move the paddle right
            self.grid_state[self.grid_size - 1] = np.roll(self.grid_state[self.grid_size - 1], shift=1)
        elif action == 2: # stay
            pass
            
        # Check for coin collection or bomb collection
        for x in range(self.grid_size):
            if self.grid_state[self.grid_size - 1, x] == 1: # if there is a part of the paddle at this position
                if self.grid_state[self.grid_size - 2, x] == 3: # if there is a coin above the paddle
                    reward += 3 # collect the coin and add the reward
                    self.grid_state[self.grid_size - 2, x] = 0 # remove the coin from the grid
                elif self.grid_state[self.grid_size - 2, x] == -5: # if there is a bomb above the paddle
                    reward -= 5 # collect the bomb and add the penalty
                    self.grid_state[self.grid_size - 2, x] = 0 # remove the bomb from the grid
        
        # Move all coins and bombs down by one cell except for the bottom row
        # Since np.roll wraps around, we need to set the top row to 0 after rolling to prevent coins and bombs from reappearing at the top after being rolled down
        self.grid_state[:-1] = np.roll(self.grid_state[:-1], shift=1, axis=0)
        self.grid_state[0] = 0

        # Add new coins and bombs to the top row based on the coin rate and bomb rate
        for x in range(self.grid_size):
            if np.random.rand() < 0.5: # 50% chance to do coin check or bomb check
                if np.random.rand() < self.coin_rate:
                    self.grid_state[0, x] = 3 # place a coin
            else:
                if np.random.rand() < self.bomb_rate:
                    self.grid_state[0, x] = -5 # place a bomb

        return reward
    
    # Function to place a coin at the specified position
    def place_coin(self, x: int, y: int):
        self.grid_state[x, y] = 3
    
    # Function to place a bomb at the specified position
    def place_bomb(self, x: int, y: int):
        self.grid_state[x, y] = -5


# Test the CoinGame environment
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