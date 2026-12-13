import gymnasium as gym
import imageio
from stable_baselines3 import PPO

MODEL_PATH = "ppo_lunar_lander_master"
OUTPUT_GIF = "media/lunarlander_demo.gif"
NUM_TRIALS = 10

model = PPO.load(MODEL_PATH)
env = gym.make("LunarLander-v3", render_mode="rgb_array")

best_reward = float("-inf")
best_frames = []

for trial in range(NUM_TRIALS):
    obs, _ = env.reset()
    frames = []
    total_reward = 0.0

    for _ in range(600):
        frames.append(env.render())
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            for _ in range(15):
                frames.append(env.render())
            break

    print(f"Trial {trial + 1}: reward = {total_reward:.1f} ({len(frames)} frames)")
    if total_reward > best_reward:
        best_reward = total_reward
        best_frames = frames

env.close()

imageio.mimsave(OUTPUT_GIF, best_frames, fps=30, loop=0)
print(f"\nSaved best landing (reward = {best_reward:.1f}) to {OUTPUT_GIF}")