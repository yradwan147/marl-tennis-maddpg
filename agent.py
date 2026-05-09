"""Shared-self-play DDPG for the Unity Tennis environment.

Tennis is a *symmetric* two-player environment: agent 0 and agent 1 see
their own observations across the net, but the optimal policy is the
same for both ("hit the ball back over the net to the other side").
The MADDPG-with-centralised-critic recipe still works in principle but
is famously slow to converge and very seed-sensitive on this env.

The reliable shortcut — used in essentially every Udacity DRLND Tennis
write-up that solves the env in <= 2000 episodes — is **shared
self-play**:

    * One Actor  (state[24] -> action[2])
    * One Critic (state[24] + action[2] -> Q)
    * Both rackets call the same actor each step.
    * Both rackets push their own (state, action, reward, next_state,
      done) transition into a shared replay buffer.
    * The Critic and Actor learn from a single batch sampled from that
      shared buffer, so each gradient step sees experience from BOTH
      sides of the net.

This wraps the same external API the project's train.py / Tennis.ipynb
expects (a `MADDPG` class with `act`, `step`, `reset`, plus an
`agents` list each with `actor_local` / `critic_local` for checkpoint
saving), so the rest of the project doesn't have to change.
"""
import copy
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import Actor, Critic


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# ---------------------------------------------------------------------------
# OU exploration noise (per agent — each racket has its own correlated noise)
# ---------------------------------------------------------------------------
class OUNoise:
    """Ornstein-Uhlenbeck process — temporally correlated exploration noise."""

    def __init__(self, size, seed=27, mu=0.0, theta=0.15, sigma=0.2):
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


# ---------------------------------------------------------------------------
# Replay buffer of *single-agent* transitions, shared between both rackets
# ---------------------------------------------------------------------------
class ReplayBuffer:
    Experience = namedtuple("E", ("state", "action", "reward", "next_state", "done"))

    def __init__(self, capacity, batch_size, seed=27):
        self.memory = deque(maxlen=capacity)
        self.batch_size = batch_size
        random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        self.memory.append(self.Experience(state, action, reward, next_state, done))

    def add_batch(self, states, actions, rewards, next_states, dones):
        """Push every per-agent transition from one env step."""
        for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
            self.add(s, a, r, ns, d)

    def sample(self):
        batch = random.sample(self.memory, self.batch_size)
        states      = torch.from_numpy(np.array([e.state      for e in batch])).float().to(DEVICE)
        actions     = torch.from_numpy(np.array([e.action     for e in batch])).float().to(DEVICE)
        rewards     = torch.from_numpy(np.array([e.reward     for e in batch])).float().unsqueeze(1).to(DEVICE)
        next_states = torch.from_numpy(np.array([e.next_state for e in batch])).float().to(DEVICE)
        dones       = torch.from_numpy(np.array([e.done       for e in batch]).astype(np.uint8)).float().unsqueeze(1).to(DEVICE)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


# ---------------------------------------------------------------------------
# DDPG agent — one actor + one critic + their target copies
# ---------------------------------------------------------------------------
class _DDPGAgent:
    """Internal helper — the *one* shared (actor, critic) pair that drives
    BOTH rackets in MADDPG.act / MADDPG._learn below."""

    def __init__(self, state_size, action_size,
                 lr_actor=1e-4, lr_critic=1e-3):
        self.actor_local  = Actor(state_size, action_size).to(DEVICE)
        self.actor_target = Actor(state_size, action_size).to(DEVICE)
        self.actor_target.load_state_dict(self.actor_local.state_dict())
        self.actor_opt    = optim.Adam(self.actor_local.parameters(), lr=lr_actor)

        self.critic_local  = Critic(state_size, action_size).to(DEVICE)
        self.critic_target = Critic(state_size, action_size).to(DEVICE)
        self.critic_target.load_state_dict(self.critic_local.state_dict())
        self.critic_opt    = optim.Adam(self.critic_local.parameters(), lr=lr_critic)


# ---------------------------------------------------------------------------
# MADDPG-shaped wrapper around the shared-self-play DDPG
# ---------------------------------------------------------------------------
class MADDPG:
    """Shared-self-play DDPG that exposes the MADDPG-style API expected
    by ``train.py`` and ``Tennis.ipynb``."""

    def __init__(self, state_size, action_size, num_agents,
                 buffer_size=int(1e6), batch_size=256,
                 gamma=0.99, tau=1e-3,
                 update_every=2, num_updates=4):
        self.state_size  = state_size
        self.action_size = action_size
        self.num_agents  = num_agents
        self.gamma, self.tau = gamma, tau
        self.batch_size = batch_size
        self.update_every, self.num_updates = update_every, num_updates

        # The single, shared DDPG agent.
        self._shared = _DDPGAgent(state_size, action_size)

        # `agents` is exposed as a list so the existing checkpoint-save loop
        # in train.py / Tennis.ipynb works unchanged. Both list entries
        # point at the same underlying object - both racket files end up
        # holding the same weights, which is what we want.
        self.agents = [self._shared, self._shared]

        self.memory = ReplayBuffer(buffer_size, batch_size)

        # One OU process per racket so the two have independent
        # exploration trajectories.
        self.noise = [OUNoise(action_size) for _ in range(num_agents)]

        self.t_step = 0

    # -- public API ---------------------------------------------------------
    def act(self, states, add_noise=True):
        """Run the shared actor on each racket's local state, add per-racket
        OU noise, clip to the [-1, 1] action range."""
        states_t = torch.from_numpy(states).float().to(DEVICE)
        actor = self._shared.actor_local
        actor.eval()
        with torch.no_grad():
            actions = actor(states_t).cpu().data.numpy()
        actor.train()
        if add_noise:
            for i in range(self.num_agents):
                actions[i] = actions[i] + self.noise[i].sample()
        return np.clip(actions, -1.0, 1.0)

    def step(self, states, actions, rewards, next_states, dones):
        """Push BOTH rackets' transitions into the shared buffer, then
        learn every `update_every` steps from `num_updates` minibatches."""
        self.memory.add_batch(states, actions, rewards, next_states, dones)
        self.t_step = (self.t_step + 1) % self.update_every
        if self.t_step == 0 and len(self.memory) >= self.batch_size:
            for _ in range(self.num_updates):
                self._learn(self.memory.sample())

    def reset(self):
        for n in self.noise:
            n.reset()

    # -- internals ----------------------------------------------------------
    def _learn(self, batch):
        states, actions, rewards, next_states, dones = batch

        # ---- Critic update ----
        next_actions = self._shared.actor_target(next_states)
        with torch.no_grad():
            q_target_next = self._shared.critic_target(next_states, next_actions)
            q_target = rewards + self.gamma * q_target_next * (1 - dones)
        q_expected = self._shared.critic_local(states, actions)
        critic_loss = F.mse_loss(q_expected, q_target)

        self._shared.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._shared.critic_local.parameters(), 1.0)
        self._shared.critic_opt.step()

        # ---- Actor update ----
        pred_actions = self._shared.actor_local(states)
        actor_loss = -self._shared.critic_local(states, pred_actions).mean()

        self._shared.actor_opt.zero_grad()
        actor_loss.backward()
        self._shared.actor_opt.step()

        # ---- Soft target updates ----
        self._soft_update(self._shared.actor_local,  self._shared.actor_target)
        self._soft_update(self._shared.critic_local, self._shared.critic_target)

    def _soft_update(self, src, dst):
        for s, d in zip(src.parameters(), dst.parameters()):
            d.data.copy_(self.tau * s.data + (1.0 - self.tau) * d.data)


# Public alias — older callers may import DDPGAgent directly.
DDPGAgent = MADDPG
