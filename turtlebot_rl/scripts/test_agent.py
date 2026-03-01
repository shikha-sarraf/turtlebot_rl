import gymnasium as gym
from stable_baselines3 import DQN
import sys
import os

# Add the parent directory to the path so it can find the 'src' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Now import from the src folder
from src.environment import TurtleBot3Env
import time

# 1. Load the environment in GUI mode to watch the robot
env = TurtleBot3Env() 

# 2. Load the trained model
model = DQN.load("models/dqn_turtlebot_burger")

# 3. Evaluation Loop
obs, info = env.reset()
for _ in range(2000):
    # Predict the best action based on current LiDAR/Goal state
    action, _states = model.predict(obs, deterministic=True)
    action = action.item()
    
    # Apply action to the environment
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Slow down the loop slightly so you can see the movement
    time.sleep(1./60.)
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()
