from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
import sys, os, shutil, datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.env2 import TurtleBot3EnvContinuous

NUM_ENVS = 4

def make_env():
    def _init():
        return TurtleBot3EnvContinuous(render_mode="direct")
    return _init

if __name__ == '__main__':
    log_path = os.path.join(os.path.dirname(__file__), "../logs/")
    os.makedirs(log_path, exist_ok=True)

    save_path = os.path.join(os.path.dirname(__file__), "models", "ppo_turtlebot_continuous")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=50000 // NUM_ENVS,
        save_path=os.path.join(os.path.dirname(__file__), "models", "checkpoints/"),
        name_prefix="ppo_continuous_ckpt"
    )

    if os.path.exists(save_path + ".zip"):
        print("Loading existing model for continued training...")
        env = SubprocVecEnv([make_env() for _ in range(NUM_ENVS)])
        model = PPO.load(save_path, env=env, tensorboard_log=log_path,
                         custom_objects={"learning_rate": 3e-4, "clip_range": 0.2})
    else:
        print(f"Training from scratch with {NUM_ENVS} parallel environments (headless)...")
        env = SubprocVecEnv([make_env() for _ in range(NUM_ENVS)])
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            ent_coef=0.005,
            policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0),
            tensorboard_log=log_path
        )

    model.verbose = 1
    print("Training with PPO (continuous, vectorized, headless)...")
    try:
        model.learn(
            total_timesteps=1500000,
            reset_num_timesteps=False,
            callback=checkpoint_callback
        )
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback; traceback.print_exc()

    model.save(save_path)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    shutil.copy(save_path + ".zip", save_path + f"_backup_{timestamp}.zip")
    print(f"Saved: ppo_turtlebot_continuous_backup_{timestamp}.zip")
    print("Done!")
    env.close()
