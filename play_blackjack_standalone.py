import gymnasium as gym


def print_state(obs):
    player_sum, dealer_card, usable_ace = obs

    print("\n----------------------")
    print(f"Your sum:        {player_sum}")
    print(f"Dealer showing:  {dealer_card}")
    print(f"Usable ace:      {usable_ace}")
    print("----------------------")


def main():
    env = gym.make("Blackjack-v1", sab=True)

    while True:
        obs, info = env.reset()
        done = False

        print("\n=== New Blackjack Game ===")

        while not done:
            print_state(obs)

            choice = input("Hit or stick? [h/s/q]: ").lower().strip()

            if choice == "q":
                env.close()
                print("Goodbye!")
                return

            if choice == "h":
                action = 1
            elif choice == "s":
                action = 0
            else:
                print("Please type h, s, or q.")
                continue

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        print("\n=== Game Over ===")

        if reward == 1:
            print("You won! Reward = +1")
        elif reward == -1:
            print("You lost. Reward = -1")
        else:
            print("Draw. Reward = 0")

        again = input("\nPlay again? [y/n]: ").lower().strip()

        if again != "y":
            break

    env.close()
    print("Goodbye!")


if __name__ == "__main__":
    main()