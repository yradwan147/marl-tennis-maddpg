# Multi-Agent Reinforcement Learning — Tennis (MADDPG)

Final project for Udacity's *Deep Reinforcement Learning Nanodegree*
(nd893) — Collaboration & Competition. A from-scratch MADDPG
implementation that solves the Unity ML-Agents Tennis environment, where
two rackets keep a ball in play; a +0.1 reward for hitting it over the
net, -0.01 for letting it touch the floor.

The environment is considered solved when the rolling 100-episode
maximum-of-the-two-agents score is ≥ +0.5.

## Files

```
model.py    Actor + (centralised) Critic networks
agent.py    DDPGAgent + MADDPG coordinator + ReplayBuffer + OUNoise
train.py    CLI training loop using unityagents
README.md   You are here
```

## Architecture

* **Decentralised actors** — each agent has its own Actor network that
  observes only its own state, so at execution time the agents are
  independent.
* **Centralised critics** — each agent has a Critic that takes the
  joint state and joint action of *all* agents. This is the key
  insight of MADDPG: it makes the value targets stationary even
  though every agent's policy is changing.
* **Shared replay buffer** of joint experience tuples; we sample one
  batch per learning step and update each agent's actor/critic on the
  same batch.
* **Ornstein-Uhlenbeck noise** on the actors during training for
  temporally correlated exploration.
* **Soft updates** (τ = 1e-3) of every target network after each
  learning step.

## Hyperparameters

| Param | Value |
|---|---|
| Buffer size | 100 000 |
| Batch size | 128 |
| Gamma | 0.99 |
| Tau | 1e-3 |
| Actor LR / Critic LR | 1e-4 / 1e-3 |
| Hidden layers | 256 → 128 with BatchNorm on the first layer |

## Running

```bash
# 1. Download the Unity Tennis executable per the upstream rubric:
#    https://github.com/udacity/deep-reinforcement-learning/blob/master/p3_collab-compet/README.md

# 2. Install requirements
pip install torch numpy unityagents

# 3. Train
python3 train.py --env path/to/Tennis_Linux/Tennis.x86_64 --episodes 5000
```

Trained networks are saved as `checkpoint_actor_{0,1}.pth` and
`checkpoint_critic_{0,1}.pth` once the environment is solved.

## Standing-out work

* `BatchNorm1d` after the first dense layer in both Actor and Critic
  stabilises learning when state magnitudes vary across environment
  resets.
* Critic gradient clipping (`clip_grad_norm_=1.0`) is applied
  unconditionally — without it the critic loss occasionally spikes and
  poisons the actor update.
* `act()` defensively switches the actor to `eval()` to bypass the
  BatchNorm running stats during inference.

## License

Educational submission for Udacity nd893. Unity ML-Agents Tennis
environment © Unity / Udacity.
