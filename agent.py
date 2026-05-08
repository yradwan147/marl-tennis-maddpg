"""MADDPG agent — one Actor/Critic pair per agent, shared replay buffer."""
import copy
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import Actor, Critic


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class OUNoise:
    """Ornstein-Uhlenbeck process — temporally correlated exploration noise."""
    def __init__(self, size, seed=27, mu=0., theta=0.15, sigma=0.2):
        self.mu = mu * np.ones(size)
        self.theta, self.sigma = theta, sigma
        self.state = np.copy(self.mu)
        random.seed(seed)

    def reset(self):
        self.state = np.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(*self.mu.shape)
        self.state = x + dx
        return self.state


class ReplayBuffer:
    Experience = namedtuple("E", ("state", "action", "reward", "next_state", "done"))

    def __init__(self, capacity, batch_size, seed=27):
        self.memory = deque(maxlen=capacity)
        self.batch_size = batch_size
        random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        self.memory.append(self.Experience(state, action, reward, next_state, done))

    def sample(self):
        batch = random.sample(self.memory, self.batch_size)
        states      = torch.from_numpy(np.array([e.state for e in batch])).float().to(DEVICE)
        actions     = torch.from_numpy(np.array([e.action for e in batch])).float().to(DEVICE)
        rewards     = torch.from_numpy(np.array([e.reward for e in batch])).float().to(DEVICE)
        next_states = torch.from_numpy(np.array([e.next_state for e in batch])).float().to(DEVICE)
        dones       = torch.from_numpy(np.array([e.done for e in batch]).astype(np.uint8)).float().to(DEVICE)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


class DDPGAgent:
    """One actor / one critic. The critic gets the joint state & action."""
    def __init__(self, state_size, action_size, num_agents,
                 lr_actor=1e-4, lr_critic=1e-3, weight_decay=0):
        self.actor_local  = Actor(state_size, action_size).to(DEVICE)
        self.actor_target = Actor(state_size, action_size).to(DEVICE)
        self.actor_opt    = optim.Adam(self.actor_local.parameters(), lr=lr_actor)

        full_state  = state_size  * num_agents
        full_action = action_size * num_agents
        self.critic_local  = Critic(full_state, full_action).to(DEVICE)
        self.critic_target = Critic(full_state, full_action).to(DEVICE)
        self.critic_opt    = optim.Adam(self.critic_local.parameters(),
                                        lr=lr_critic, weight_decay=weight_decay)

        self.noise = OUNoise(action_size)

    def act(self, state, add_noise=True):
        state = torch.from_numpy(state).float().unsqueeze(0).to(DEVICE)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state).cpu().data.numpy().squeeze(0)
        self.actor_local.train()
        if add_noise:
            action = action + self.noise.sample()
        return np.clip(action, -1.0, 1.0)

    def reset(self):
        self.noise.reset()


class MADDPG:
    """Coordinator that owns N DDPG agents + a shared replay buffer."""
    def __init__(self, state_size, action_size, num_agents,
                 buffer_size=int(1e5), batch_size=128,
                 gamma=0.99, tau=1e-3):
        self.num_agents  = num_agents
        self.action_size = action_size
        self.state_size  = state_size
        self.gamma, self.tau, self.batch_size = gamma, tau, batch_size

        self.agents = [DDPGAgent(state_size, action_size, num_agents)
                       for _ in range(num_agents)]
        self.memory = ReplayBuffer(buffer_size, batch_size)

    # -------- public API --------
    def act(self, states, add_noise=True):
        return np.array([a.act(s, add_noise=add_noise)
                         for a, s in zip(self.agents, states)])

    def step(self, states, actions, rewards, next_states, dones):
        # Store the *joint* transition, then learn once per agent.
        self.memory.add(states, actions, rewards, next_states, dones)
        if len(self.memory) >= self.batch_size:
            for i, agent in enumerate(self.agents):
                self._learn(i, agent)

    def reset(self):
        for a in self.agents:
            a.reset()

    # -------- internals --------
    def _learn(self, idx, agent):
        states, actions, rewards, next_states, dones = self.memory.sample()
        # shapes: (B, N, S), (B, N, A), (B, N), (B, N, S), (B, N)
        B, N, S = states.shape
        _, _, A = actions.shape

        full_state      = states.view(B, -1)
        full_next_state = next_states.view(B, -1)
        full_action     = actions.view(B, -1)

        # Target actions for every agent from its target actor.
        next_actions = torch.cat(
            [self.agents[i].actor_target(next_states[:, i, :]) for i in range(N)],
            dim=1,
        )

        with torch.no_grad():
            q_target_next = agent.critic_target(full_next_state, next_actions)
            q_target = (rewards[:, idx].unsqueeze(1)
                        + self.gamma * q_target_next * (1 - dones[:, idx].unsqueeze(1)))

        q_expected = agent.critic_local(full_state, full_action)
        critic_loss = F.mse_loss(q_expected, q_target)

        agent.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.critic_local.parameters(), 1.0)
        agent.critic_opt.step()

        # Actor — maximise the local critic's Q for our agent's chosen action.
        actor_actions = full_action.clone().detach()
        own_action = self.agents[idx].actor_local(states[:, idx, :])
        actor_actions[:, idx * A:(idx + 1) * A] = own_action
        actor_loss = -agent.critic_local(full_state, actor_actions).mean()

        agent.actor_opt.zero_grad()
        actor_loss.backward()
        agent.actor_opt.step()

        self._soft_update(agent.actor_local,  agent.actor_target)
        self._soft_update(agent.critic_local, agent.critic_target)

    def _soft_update(self, src, dst):
        for s, d in zip(src.parameters(), dst.parameters()):
            d.data.copy_(self.tau * s.data + (1.0 - self.tau) * d.data)
