import numpy as np
import gymnasium as gym

# Load trained Q-table
q_values = np.load(
    "saved_models/blackjack_q.npy",
    allow_pickle=True
).item()

# Create environment
env = gym.make(
    "Blackjack-v1",
    sab=True,
    render_mode="human"
)

n_games = 100

wins = 0
losses = 0
draws = 0

for game in range(n_games):

    obs, info = env.reset()
    done = False

    print(f"\n=== Game {game+1} ===")

    while not done:

        player_sum, dealer_card, usable_ace = obs

        print(f"Player: {player_sum}")
        print(f"Dealer: {dealer_card}")
        print(f"Usable ace: {usable_ace}")

        # Choose best learned action
        action = int(np.argmax(q_values[obs]))

        action_name = "HIT" if action == 1 else "STICK"
        print("Agent action:", action_name)

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

    print("Reward:", reward)

    if reward == 1:
        wins += 1
    elif reward == -1:
        losses += 1
    else:
        draws += 1

print("\n===== Final Results =====")
print("Wins:", wins)
print("Losses:", losses)
print("Draws:", draws)

win_rate = wins / n_games
print("Win rate:", win_rate)

env.close()