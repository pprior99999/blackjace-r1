
import gymnasium as gym

env = gym.make("Blackjack-v1", sab=True, render_mode="human")

while True:
    obs, info = env.reset()
    done = False

    while not done:
        #print("\nObservation:", obs)

        choice = input("Hit or stick? [h/s/q]: ").lower().strip()
        player_sum, dealer_card, usable_ace = obs

        print(f"\nPlayer sum: {player_sum}")
        print(f"Dealer showing: {dealer_card}")
        print(f"Usable ace: {usable_ace}")
        
        if choice == "q":
            env.close()
            raise SystemExit

        action = 1 if choice == "h" else 0

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    print("Game over. Reward:", reward)

    again = input("Play again? [y/n]: ").lower().strip()
    if again != "y":
        break

env.close()