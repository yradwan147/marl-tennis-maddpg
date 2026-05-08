"""Train a MADDPG agent on the Tennis Unity environment.

Usage:
    python3 train.py --env Tennis_Linux/Tennis.x86_64 --episodes 5000

The Unity environment isn't bundled — download it per the project README,
then point this script at the executable.
"""
import argparse
from collections import deque

import numpy as np
import torch
from unityagents import UnityEnvironment

from agent import MADDPG


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env",      required=True, help="Path to Unity Tennis executable.")
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--target",   type=float, default=0.5,
                   help="Average score (over 100 episodes) needed to consider the env solved.")
    p.add_argument("--save",     default="checkpoint")
    return p.parse_args()


def main():
    args = parse_args()
    env = UnityEnvironment(file_name=args.env)
    brain_name = env.brain_names[0]
    brain = env.brains[brain_name]

    info = env.reset(train_mode=True)[brain_name]
    num_agents = len(info.agents)
    action_size = brain.vector_action_space_size
    state_size  = info.vector_observations.shape[1]
    print(f"Tennis env: {num_agents} agents, state_size={state_size}, action_size={action_size}")

    agent = MADDPG(state_size, action_size, num_agents)
    scores_window = deque(maxlen=100)
    all_scores = []

    for episode in range(1, args.episodes + 1):
        info = env.reset(train_mode=True)[brain_name]
        states = info.vector_observations
        agent.reset()
        scores = np.zeros(num_agents)
        while True:
            actions = agent.act(states)
            info = env.step(actions)[brain_name]
            next_states = info.vector_observations
            rewards = np.array(info.rewards)
            dones = np.array(info.local_done, dtype=int)
            agent.step(states, actions, rewards, next_states, dones)
            states = next_states
            scores += rewards
            if dones.any():
                break
        score = scores.max()
        scores_window.append(score)
        all_scores.append(score)
        avg = np.mean(scores_window)
        print(f"Ep {episode:5d}\tscore={score:.2f}\trolling100={avg:.3f}", end="\r")
        if episode % 100 == 0:
            print(f"\nEpisode {episode}: rolling-100 mean = {avg:.3f}")
        if avg >= args.target and len(scores_window) == 100:
            print(f"\nSolved in {episode} episodes — saving checkpoints")
            for i, a in enumerate(agent.agents):
                torch.save(a.actor_local.state_dict(),  f"{args.save}_actor_{i}.pth")
                torch.save(a.critic_local.state_dict(), f"{args.save}_critic_{i}.pth")
            break

    env.close()
    np.save(f"{args.save}_scores.npy", np.array(all_scores))


if __name__ == "__main__":
    main()
