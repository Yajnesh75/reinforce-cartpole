import time
import gym
import torch

from model import Policy


def watch_agent(episodes=3):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")

    s_size = env.observation_space.shape[0]
    a_size = env.action_space.n

    # Load the saved weights into a fresh Policy model
    policy = Policy(s_size, a_size, h_size=16, device=device).to(device)
    policy.load_state_dict(torch.load("cartpole_reinforce.pt", map_location=device))
    policy.eval()

    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            env.render()  # Opens a window to show CartPole live
            action, _ = policy.act(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            time.sleep(0.02)  # Slows it down slightly so it's easy to watch

        print(f"Episode {ep} finished with reward: {total_reward}")

    env.close()


if __name__ == "__main__":
    watch_agent(episodes=3)