from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import sys, os, shutil, datetime

log_path = os.path.join(os.path.dirname(__file__), "../logs/")
os.makedirs(log_path, exist_ok=True)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.env1 import TurtleBot3Env

env = TurtleBot3Env()
save_path = os.path.join(os.path.dirname(__file__), "models", "ppo_turtlebot")
os.makedirs(os.path.dirname(save_path), exist_ok=True)

# Save a checkpoint every 50k steps so progress is never lost
checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path=os.path.join(os.path.dirname(__file__), "models", "checkpoints/"),
    name_prefix="ppo_turtlebot_ckpt"
)

if os.path.exists(save_path + ".zip"):
    print("Loading existing model for continued training...")
    model = PPO.load(save_path, env=env, tensorboard_log=log_path,
                     custom_objects={"learning_rate": 1e-5, "clip_range": 0.2})
else:
    print("No existing model found, training from scratch...")
    model = PPO(
        "MlpPolicy", env, verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        ent_coef=0.005,
        tensorboard_log=log_path
    )

model.verbose = 1
print("Training with PPO...")
try:
    model.learn(
        total_timesteps=750000,
        reset_num_timesteps=False,
        callback=checkpoint_callback
    )
except Exception as e:
    print(f"ERROR: {e}")
    import traceback; traceback.print_exc()

model.save(save_path)
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
shutil.copy(save_path + ".zip", save_path + f"_backup_{timestamp}.zip")
print(f"Model saved and backed up as ppo_turtlebot_backup_{timestamp}.zip")
print("Done!")
env.close()