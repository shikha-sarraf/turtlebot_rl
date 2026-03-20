from stable_baselines3 import PPO
import sys, os, time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.environment import TurtleBot3Env

env = TurtleBot3Env()

model_path = os.path.join(os.path.dirname(__file__), "models", "dqn_turtlebot_burger")
model = PPO.load(model_path, env=env)
print("Model loaded!")

obs, info = env.reset()

episode      = 0
goals_reached = 0
collisions   = 0
stuck        = 0
timeouts     = 0

for _ in range(5000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action.item())
    time.sleep(1. / 60.)

    if terminated or truncated:
        episode += 1

        if reward >= 100:
            # Goal reward is 200 — clearly a success
            goals_reached += 1
            outcome = "GOAL REACHED ✓ "
        elif reward <= -8:
            # Stuck penalty is -10, collision is -5 (possibly combined with other penalties)
            # -8 threshold cleanly separates these from normal step penalties
            if reward <= -8 and reward > -8.5:
                # Likely pure collision without stuck
                collisions += 1
                outcome = "COLLISION ✗   "
            else:
                # Stuck (terminated with -10 penalty) or collision+stuck
                stuck += 1
                outcome = "STUCK ✗      "
        elif truncated:
            timeouts += 1
            outcome = "TIMEOUT ...  "
        else:
            # Small negative reward at natural termination — treat as collision
            collisions += 1
            outcome = "COLLISION ✗   "

        print(
            f"Episode {episode}: {outcome} "
            f"reward={reward:.1f}  "
            f"(goals={goals_reached}, collisions={collisions}, "
            f"stuck={stuck}, timeouts={timeouts})"
        )
        obs, info = env.reset()

print("\n── Final Summary ──────────────────────────────")
print(f"  Episodes   : {episode}")
print(f"  Goals      : {goals_reached}  ({100*goals_reached/max(episode,1):.1f}%)")
print(f"  Collisions : {collisions}  ({100*collisions/max(episode,1):.1f}%)")
print(f"  Stuck      : {stuck}  ({100*stuck/max(episode,1):.1f}%)")
print(f"  Timeouts   : {timeouts}  ({100*timeouts/max(episode,1):.1f}%)")

env.close()