from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import gym
import torch
import torch.optim as optim

from model import Policy


def reinforce(env, policy, optimizer, n_training_episodes, max_t, gamma, print_every):
    scores_deque = deque(maxlen=100)
    scores = []

    for i_episode in range(1, n_training_episodes + 1):
        saved_log_probs = []
        rewards = []
        state = env.reset()

        for t in range(max_t):
            action, log_prob = policy.act(state)
            saved_log_probs.append(log_prob)
            state, reward, done, _ = env.step(action)
            rewards.append(reward)
            if done:
                break

        scores_deque.append(sum(rewards))
        scores.append(sum(rewards))

        # Discounted returns (reward-to-go) computed backwards
        returns = deque(maxlen=max_t)
        for t in range(len(rewards))[::-1]:
            disc_return_t = returns[0] if len(returns) > 0 else 0
            returns.appendleft(gamma * disc_return_t + rewards[t])

        # Standardize returns
        eps = np.finfo(np.float32).eps.item()
        returns = torch.tensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + eps)

        # Policy loss & weight update
        policy_loss = [-log_prob * r for log_prob, r in zip(saved_log_probs, returns)]
        policy_loss = torch.cat(policy_loss).sum()

        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()

        if i_episode % print_every == 0:
            print(f"Episode {i_episode}\tAverage Score: {np.mean(scores_deque):.2f}")

    return scores


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")

    s_size = env.observation_space.shape[0]
    a_size = env.action_space.n

    policy = Policy(s_size, a_size, h_size=16, device=device).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=1e-2)

    scores = reinforce(
        env, policy, optimizer,
        n_training_episodes=1000,
        max_t=1000,
        gamma=1.0,
        print_every=100,
    )

    # Save the trained weights
    torch.save(policy.state_dict(), "cartpole_reinforce.pt")
    print("Saved trained model to cartpole_reinforce.pt")

    # Show training progress chart
    plt.plot(scores)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("REINFORCE on CartPole-v1")
    plt.show()