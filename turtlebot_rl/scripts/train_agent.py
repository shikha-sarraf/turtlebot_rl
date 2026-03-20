from stable_baselines3 import DQN
import sys, os

log_path = os.path.join(os.path.dirname(__file__), "../logs/")
os.makedirs(log_path, exist_ok=True)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.environment import TurtleBot3Env

env = TurtleBot3Env()
save_path = os.path.join(os.path.dirname(__file__), "models", "dqn_turtlebot_burger")
os.makedirs(os.path.join(os.path.dirname(__file__), "models"), exist_ok=True)

if os.path.exists(save_path + ".zip"):
    print("Loading existing model to continue training...")
    model = DQN.load(save_path, env=env)
    model.tensorboard_log = log_path
else:
    print("No model found — training from scratch...")
    model = DQN(
        "MlpPolicy", env, verbose=1,
        learning_rate=1e-3,
        buffer_size=50000,
        batch_size=32,
        learning_starts=1000,
        exploration_fraction=0.5,
        exploration_final_eps=0.05,
        train_freq=4,
        tensorboard_log=log_path
    )

print("Starting training...")
try:
    model.learn(total_timesteps=1000000, reset_num_timesteps=True)
except Exception as e:
    print(f"ERROR: {e}")
    import traceback; traceback.print_exc()

model.save("new_training")
print("Training complete and model saved!")
env.close()
