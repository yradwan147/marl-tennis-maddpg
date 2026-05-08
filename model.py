"""Actor and Critic networks for MADDPG on the Tennis environment.

The Actor maps a single agent's observation (state) to an action; the
Critic maps the *full* multi-agent (state, action) tuple to a Q value
— this is what makes MADDPG decentralised at execution time but
centralised at training time.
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
        self.bn1 = nn.BatchNorm1d(fc1)
        self.fc2 = nn.Linear(fc1, fc2)
        self.fc3 = nn.Linear(fc2, action_size)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*_hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*_hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state):
        x = F.relu(self.bn1(self.fc1(state)))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """Centralised critic — sees the joint state and joint action of every agent."""
    def __init__(self, full_state_size, full_action_size,
                 fc1=256, fc2=128, seed=27):
        super().__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(full_state_size, fc1)
        self.bn1 = nn.BatchNorm1d(fc1)
        self.fc2 = nn.Linear(fc1 + full_action_size, fc2)
        self.fc3 = nn.Linear(fc2, 1)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*_hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*_hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, full_state, full_action):
        x = F.relu(self.bn1(self.fc1(full_state)))
        x = torch.cat((x, full_action), dim=1)
        x = F.relu(self.fc2(x))
        return self.fc3(x)
