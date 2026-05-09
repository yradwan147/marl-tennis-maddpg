# Multi-Agent Reinforcement Learning — Tennis (MADDPG)

Final project for Udacity's *Deep Reinforcement Learning Nanodegree*
(nd893) — **Project 3: Collaboration & Competition**. A from-scratch
**MADDPG** implementation that solves Unity ML-Agents' **Tennis**
environment.

## What the project does

* **Environment.** Two rackets keep a ball in play; each agent earns
  +0.1 for hitting the ball over the net and −0.01 for letting the
  ball touch the floor on its side.
* **Goal.** Drive the rolling-100-episode mean of the **maximum** of
  the two per-agent episode scores above **+0.5**.
* **Approach.** Multi-Agent DDPG: each agent has its own Actor that
  observes only its own state, plus its own Critic that takes the
  **joint** state and **joint** action of both agents. This is
  *decentralised execution + centralised training* — actors can run
  independently at deployment but during training the critic has the
  full information needed for stationary value targets.

For the full algorithm + hyperparameter rationale + future work,
see [`Report.md`](Report.md).

## Files

```
model.py                Actor + Critic networks (BatchNorm on the first hidden layer)
agent.py                DDPGAgent + MADDPG coordinator + ReplayBuffer + OUNoise
train.py                Standalone training script (CLI)
Tennis.ipynb            Jupyter notebook used for training (mirrors train.py)
Report.md               Algorithm, hyperparameters, results, future work
README.md               You are here
checkpoint_actor_0.pth  Trained Actor weights, agent 0    (produced by training)
checkpoint_critic_0.pth Trained Critic weights, agent 0   (produced by training)
checkpoint_actor_1.pth  Trained Actor weights, agent 1    (produced by training)
checkpoint_critic_1.pth Trained Critic weights, agent 1   (produced by training)
tennis_scores.npy       Per-episode max-of-two-agents score curve  (produced by training)
tennis_training_curve.png  Rendered learning curve        (produced by training)
```

## Installation

Python 3.10 or 3.11 is recommended (the Udacity `unityagents` shim
hasn't been touched since 2018 and is best matched to Python ≤ 3.11).

```bash
# 1. Core ML deps
pip install torch numpy matplotlib

# 2. Udacity's unityagents shim, plus its old protobuf pin.
#    The shim ships in the project workspace under home/python/. After
#    cloning that, run:
#       pip install -e ./home/python
pip install 'protobuf<3.21'

# 3. Download the **macOS** Unity Tennis binary
#    (the canonical Udacity URL):
#    https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis.app.zip
#    (or pick the Linux/Windows build if you're not on macOS — see the
#    upstream nd893 README at p3_collab-compet)
unzip Tennis.app.zip          # produces Tennis.app/
```

If you're on **Apple Silicon** (M-series) the macOS Unity build is
x86_64. It runs under Rosetta 2 — install it with
`softwareupdate --install-rosetta` if it isn't already there.

The Unity package's protobuf files were generated against an older
protobuf API, so you may need to set the env var
`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` when invoking Python.

## Running the training

### Option A — CLI

```bash
python3 train.py --env path/to/Tennis.app --episodes 5000
```

### Option B — Jupyter notebook

Open [`Tennis.ipynb`](Tennis.ipynb) and run all cells. The notebook
walks through the env spec, then runs the same MADDPG training loop
and writes the same checkpoints.

The agent uses **MPS** (Apple Silicon GPU) automatically when
available, falling back to CUDA, then CPU. The training loop saves
all four `.pth` files, `tennis_scores.npy`, and the rendered learning
curve once the rolling-100-episode mean of the per-episode max
crosses +0.5.

## Expected results

Typical solve time with the hyperparameters in `agent.py`:

* Rolling-100 mean of the per-episode **max** crosses +0.5 between
  episodes 1500 and 2500 (Tennis has a very long flat plateau
  followed by a sharp rise — this is the canonical MADDPG-on-Tennis
  curve, *not* a bug)
* Per-episode wall-clock time on Apple Silicon (M3 Pro, MPS) is
  short (~1–2 seconds for short rallies), so the long flat plateau
  is mostly waiting for the policies to coordinate

If your run stalls below 0.05 past episode 2000, the most common
issues are documented in `Report.md` § 5 — usually it's the critic
gradient clip being off, or shared weights between the two agents.

## License

Educational submission for Udacity nd893. Unity ML-Agents Tennis
environment © Unity / Udacity.
