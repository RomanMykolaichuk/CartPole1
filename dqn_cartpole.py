import argparse
import math
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DQN(nn.Module):
    """Simple 2-layer MLP for Q-value estimation."""

    def __init__(self, state_dim: int, n_actions: int, hidden_size: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class ReplayBuffer:
    """A minimal replay buffer backed by deque."""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


def create_env(render_mode=None):
    return gym.make("CartPole-v1", render_mode=render_mode)


def select_action(state, policy_net, n_actions, device, steps_done, eps_start, eps_end, eps_decay):
    epsilon = eps_end + (eps_start - eps_end) * math.exp(-1.0 * steps_done / eps_decay)
    if random.random() < epsilon:
        return random.randrange(n_actions), epsilon
    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q_values = policy_net(state_tensor)
        action = int(q_values.argmax(dim=1).item())
    return action, epsilon


def train_step(policy_net, target_net, optimizer, replay_buffer, batch_size, gamma, device):
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states = torch.tensor(states, dtype=torch.float32, device=device)
    actions = torch.tensor(actions, dtype=torch.long, device=device)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
    dones = torch.tensor(dones, dtype=torch.float32, device=device)

    q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_values = target_net(next_states).max(1)[0]
        target_q_values = rewards + gamma * next_q_values * (1 - dones)

    loss = F.mse_loss(q_values, target_q_values)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def train(
    num_episodes=500,
    batch_size=64,
    gamma=0.99,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=500,
    target_update=10,
    model_path="dqn_cartpole.pt",
    resume_from: Path | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = create_env()
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy_net = DQN(state_dim, n_actions).to(device)
    target_net = DQN(state_dim, n_actions).to(device)
    if resume_from and Path(resume_from).exists():
        state_dict = torch.load(resume_from, map_location=device)
        policy_net.load_state_dict(state_dict)
        print(f"Resumed policy network from {resume_from}")
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)
    replay_buffer = ReplayBuffer(capacity=20000)

    steps_done = 0
    try:
        for episode in range(1, num_episodes + 1):
            state, info = env.reset()
            total_reward = 0.0

            while True:
                action, epsilon = select_action(
                    state, policy_net, n_actions, device, steps_done, eps_start, eps_end, eps_decay
                )
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                replay_buffer.push(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                steps_done += 1

                if len(replay_buffer) >= batch_size:
                    train_step(policy_net, target_net, optimizer, replay_buffer, batch_size, gamma, device)

                if done:
                    break

            if episode % target_update == 0:
                target_net.load_state_dict(policy_net.state_dict())

            print(f"Episode {episode}/{num_episodes} | Total Reward: {total_reward:.1f} | Epsilon: {epsilon:.3f}")

    finally:
        env.close()

    torch.save(policy_net.state_dict(), model_path)
    print(f"Saved trained model to {model_path}")
    return policy_net


def evaluate(policy_net, n_episodes=5, render=True):
    device = next(policy_net.parameters()).device
    env = create_env(render_mode="human" if render else None)
    try:
        policy_net.eval()
        for episode in range(1, n_episodes + 1):
            state, info = env.reset()
            total_reward = 0.0
            while True:
                with torch.no_grad():
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(policy_net(state_tensor).argmax(dim=1).item())

                next_state, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                state = next_state
                if terminated or truncated:
                    break
            print(f"[Eval] Episode {episode}/{n_episodes} | Total Reward: {total_reward:.1f}")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate a DQN agent on CartPole-v1.")
    parser.add_argument("--mode", choices=["train", "eval"], default="train", help="Whether to train or evaluate.")
    parser.add_argument("--model-path", type=Path, default=Path("dqn_cartpole.pt"), help="Path to save/load the model.")
    parser.add_argument("--resume-from", type=Path, help="Path to a saved model to continue training from.")
    parser.add_argument("--train-episodes", type=int, default=500, help="Number of training episodes.")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Number of evaluation episodes.")
    parser.add_argument("--render", action="store_true", help="Render environment during evaluation.")
    args = parser.parse_args()

    if args.mode == "train":
        train(
            num_episodes=args.train_episodes,
            model_path=args.model_path,
            resume_from=args.resume_from,
        )
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        env = create_env()
        state_dim = env.observation_space.shape[0]
        n_actions = env.action_space.n
        env.close()

        policy_net = DQN(state_dim, n_actions).to(device)
        if not args.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {args.model_path}")
        policy_net.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded model from {args.model_path}")
        evaluate(policy_net, n_episodes=args.eval_episodes, render=args.render)


if __name__ == "__main__":
    main()
