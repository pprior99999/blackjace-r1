import time
import numpy as np
import gymnasium as gym

from gymnasium import ObservationWrapper
from gymnasium.spaces import Box
from stable_baselines3 import PPO


class BlackjackObservationWrapper(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        self.observation_space = Box(
            low=np.array([0, 0, 0], dtype=np.float32),
            high=np.array([31, 10, 1], dtype=np.float32),
            dtype=np.float32,
        )

    def observation(self, observation):
        player_sum, dealer_card, usable_ace = observation

        return np.array(
            [player_sum, dealer_card, int(usable_ace)],
            dtype=np.float32,
        )


# Load trained PPO model
model = PPO.load("saved_models/blackjack_ppo")

# Create environment
env = gym.make(
    "Blackjack-v1",
    sab=True,
    render_mode="human"
)

env = BlackjackObservationWrapper(env)

n_games = 100

wins = 0
losses = 0
draws = 0

for game in range(n_games):
    obs, info = env.reset()
    done = False

    print(f"\n=== Game {game + 1} ===")

    while not done:
        player_sum, dealer_card, usable_ace = obs

        print(f"Player: {player_sum}")
        print(f"Dealer: {dealer_card}")
        print(f"Usable ace: {usable_ace}")

        # Choose PPO action
        action, _states = model.predict(obs, deterministic=True)
        action = int(action)

        action_name = "HIT" if action == 1 else "STICK"
        print("PPO action:", action_name)

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        time.sleep(1)

    print("Reward:", reward)

    if reward == 1:
        wins += 1
    elif reward == -1:
        losses += 1
    else:
        draws += 1

print("\n===== Final PPO Results =====")
print("Wins:", wins)
print("Losses:", losses)
print("Draws:", draws)

win_rate = wins / n_games
print(f"Win rate: {100 * win_rate:.2f}%")

env.close()