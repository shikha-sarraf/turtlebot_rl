import gymnasium as gym
from stable_baselines3 import DQN
import sys
import os

log_path = os.path.join(os.path.dirname(__file__), "../logs/")
os.makedirs(log_path, exist_ok=True)

# This adds the parent directory to the path so it can find the 'src' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Now we tell Python to look inside 'src' for the file 'environment'
from src.environment import TurtleBot3Env

# 1. Create the environment
env = TurtleBot3Env()

# 2. Instantiate the DQN Agent
# MlpPolicy: Multi-layer Perceptron (standard neural network)
model = DQN(
    "MlpPolicy", 
    env, 
    verbose=1, 
    learning_rate=1e-3, 
    buffer_size=100000,        # Increased buffer for more diverse memory
    exploration_fraction=0.2,   # 0.2 gives the robot more time to "explore" obstacles
    exploration_final_eps=0.05, # Small chance to keep exploring even after learning
    tensorboard_log=log_path  
)

# 3. Start Training
print("Starting training...")
try:
    model.learn(total_timesteps=100000)
except Exception as e:
    print(f"CRITICAL ERROR: {e}")
    input("Press Enter to close...") # This keeps the terminal open so you can read the error

# 4. Save the trained policy
model.save("models/dqn_turtlebot_burger")
print("Training complete and model saved!")
