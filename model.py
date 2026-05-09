"""Actor and Critic networks for shared-self-play DDPG on Tennis.

Tennis is a symmetric two-player environment, so the agent.py module
runs both rackets through ONE shared (Actor, Critic) pair. Both
networks therefore operate on a single agent's local state (24-dim
stacked observation), not on the joint state — the Critic's input
shape is (state_size, action_size) per the standard DDPG critic.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    lim = 1.0 / (fan_in ** 0.5)
    return -lim, lim


class Actor(nn.Module):
    def __init__(self, state_size, action_size, fc1=256, fc2=128, seed=27):
        super().__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1)
        self.bn1 = nn.Identity()  # was BatchNorm1d - BN with batch=1 inference + uninitialised running stats was driving the policy into a corner; identity is more stable on Tennis
        self.fc2 = nn.Linear(fc1, fc2)
        self.fc3 = nn.Linear(fc2, action_size)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*_hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*_hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state):
        x = F.relu(self.fc1(state))   # bn1 is now Identity per the comment in __init__
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """DDPG critic — Q(state, action) from a single agent's observation."""
    def __init__(self, state_size, action_size,
                 fc1=256, fc2=128, seed=27):
        super().__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1)
        self.bn1 = nn.Identity()  # avoid BatchNorm — batch=1 inference + uninitialised running stats can drive a fresh policy into a corner on Tennis
        self.fc2 = nn.Linear(fc1 + action_size, fc2)
        self.fc3 = nn.Linear(fc2, 1)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*_hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*_hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state, action):
        x = F.relu(self.fc1(state))
        x = torch.cat((x, action), dim=1)
        x = F.relu(self.fc2(x))
        return self.fc3(x)
