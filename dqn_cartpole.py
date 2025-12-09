import gymnasium as gym
import numpy as np
import torch


def create_env():
    """Create the CartPole environment."""
    return gym.make("CartPole-v1")


def train(env):
    # TODO: implement DQN training loop (network, replay buffer, target updates, optimization)
    print("TODO: implement DQN training")


def evaluate(env):
    # TODO: implement DQN evaluation (run episodes with the trained policy and track rewards)
    print("TODO: implement DQN evaluation")


def main():
    env = create_env()
    try:
        train(env)
        evaluate(env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
