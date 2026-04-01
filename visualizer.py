import matplotlib.pyplot as plt
import numpy as np

# NB! This visualiser only works for the coin game, and is not a general visualiser for all games

plt.ion()  # Enable interactive mode for dynamic updates

# Class for visualizing the Coin Game environment using matplotlib
class Visualizer():
    def __init__(self, grid_size: int):
        self.grid_size: int = grid_size
        self.fig, self.ax = plt.subplots(1)
    
    # Function to create the grid and set up the plot
    def create_grid(self):
        self.ax.set_xticks(np.arange(0, self.grid_size + 1, 1))
        self.ax.set_yticks(np.arange(0, self.grid_size + 1, 1))
        self.ax.grid()
        self.ax.set_xlim(0, self.grid_size)
        self.ax.set_ylim(0, self.grid_size)
        self.ax.invert_yaxis()
        self.ax.set_aspect('equal', adjustable='box')
    
    # Functions to place game elements on the grid
    def place_coin(self, column: int, row: int):
        self.ax.plot(column + 0.5, row + 0.5, 'yo')  # Place a yellow coin at the specified position
    
    def place_bomb(self, column: int, row: int):
        self.ax.plot(column + 0.5, row + 0.5, 'ro')  # Place a red bomb at the specified position
    
    def place_paddle(self, column: int, row: int):
        self.ax.plot(column + 0.5, row + 0.5, 'bs')  # Place a blue paddle at the specified position

    # Function to update the grid with the current game state and score
    def update_grid(self, grid_state: np.ndarray, score: float = None):
        self.ax.clear()
        self.create_grid()
        title = 'Coin Game'
        if score is not None:
            title += f'   Score: {int(score)}'
        self.ax.set_title(title, fontsize=12)

        # Support both legacy single-grid encoding and channelized encoding.
        if grid_state.ndim == 3 and grid_state.shape[0] >= 3:
            display_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)
            display_grid[grid_state[1] > 0.5] = 3
            display_grid[grid_state[2] > 0.5] = -5
            display_grid[grid_state[0] > 0.5] = 1
        else:
            display_grid = grid_state

        for row in range(self.grid_size):
            for column in range(self.grid_size):
                if display_grid[row, column] == 3:  # Coin
                    self.place_coin(column, row)
                elif display_grid[row, column] == -5:  # Bomb
                    self.place_bomb(column, row)
                elif display_grid[row, column] == 1:  # Paddle
                    self.place_paddle(column, row)
    
    def display(self):
        self.fig.show()
        plt.pause(0.5)

# Test code for the visualizer
if __name__ == "__main__":
    visualizer = Visualizer(10)
    visualizer.create_grid()
    center = visualizer.grid_size // 2
    visualizer.place_paddle(center - 1, visualizer.grid_size - 1)
    visualizer.place_paddle(center, visualizer.grid_size - 1)
    visualizer.place_paddle(center + 1, visualizer.grid_size - 1)
    for _ in range(5):  # Place 5 coins randomly on the grid
        x = np.random.randint(0, visualizer.grid_size)
        y = np.random.randint(0, visualizer.grid_size)
        visualizer.place_coin(x, y)
        plt.pause(0.5)  # Pause to visualize the placement of each coin
    for _ in range(3):  # Place 3 bombs randomly on the grid
        x = np.random.randint(0, visualizer.grid_size)
        y = np.random.randint(0, visualizer.grid_size)
        visualizer.place_bomb(x, y)
        plt.pause(0.5)  # Pause to visualize the placement of each bomb
    plt.ioff()  # Disable interactive mode
    plt.show()  # Keep the final plot open