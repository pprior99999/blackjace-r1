import os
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


env = gym.make("Blackjack-v1", sab=True)
env = BlackjackObservationWrapper(env)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
)

model.learn(total_timesteps=100_000)

os.makedirs("saved_models", exist_ok=True)
model.save("saved_models/blackjack_ppo")

env.close()

print("Training complete. Saved PPO model.")