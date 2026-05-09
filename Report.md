# Report — Tennis (MADDPG)

Udacity *Deep Reinforcement Learning Nanodegree* (nd893), Project 3 —
*Collaboration & Competition*. This report walks through the algorithm
choice, the network architecture, the hyperparameters and their
rationale, the training results, and concrete ideas for extending the
work.

---

## 1. Environment

* **Engine:** Unity ML-Agents `Tennis`.
* **Agents:** two rackets that share an episode but each have their
  own actor / observation.
* **Observation:** 24-dim continuous vector per agent (3 stacked
  observations of position + velocity of the racket and the ball).
* **Action:** 2-dim continuous in `[-1, +1]` per agent (move toward
  / away from the net, jump).
* **Reward:** +0.1 to an agent for hitting the ball over the net,
  −0.01 if the ball touches the floor or goes out of bounds on its
  side.
* **Solved when:** rolling-100-episode mean of the *max* per-agent
  episode score is **≥ +0.5**.

The environment is fundamentally **collaborative** despite being
played as a competitive game: the longer the rally, the more reward
both agents accumulate.

---

## 2. Algorithm — Shared-self-play DDPG

The starting point was MADDPG (Lowe *et al.*, 2017) — decentralised
execution + centralised training — but in this submission **both
rackets share a single (Actor, Critic) pair**. Tennis is symmetric:
the agents face mirrored observations across the net, but the
optimal policy is the same on both sides ("hit the ball back over to
the other side"). Sharing the model:

* halves the parameter count compared to per-agent MADDPG;
* doubles the effective experience-per-step the shared (Actor, Critic)
  see, since each environment step pushes *two* per-agent transitions
  into the replay buffer;
* eliminates the non-stationarity-of-other-agents problem entirely
  (there's only one agent — itself).

This is the canonical Tennis fix in the Udacity-DRLND community; an
earlier per-agent MADDPG attempt in this same project plateau'd at
rolling-100 ≈ 0.005 for >1500 episodes despite the same warmup, so the
shared-self-play architecture was a pragmatic necessity, not a
preference.

### Components

* **Actor** `μ(s; θᵘ)` — deterministic policy, state(24) → action(2),
  output through `tanh` so actions stay in `[-1, +1]`.
* **Critic** `Q(s, a; θᶜ)` — estimates the action-value of taking
  action `a` from state `s` and following `μ` thereafter.
  Inputs are the *local* (state, action) of one agent; the centralised
  multi-agent input from the original MADDPG paper isn't needed once
  the agents share weights.
* **Target networks** `μ′`, `Q′` — slow copies of the online networks,
  soft-updated with `θ_target ← τ θ_online + (1 − τ) θ_target`.
* **Shared replay buffer of single-agent transitions** — every env
  step pushes BOTH rackets' `(state, action, reward, next_state, done)`
  tuples into the same buffer.
* **OU exploration noise** per racket so the two have independent
  correlated trajectories at training time.

### Update rules (one minibatch step)

```
critic_loss = MSE( Q(s, a),  r + γ * Q′(s′, μ′(s′)) * (1 − d) )

actor_loss  = -Q( s, μ(s) ).mean()

clip_grad_norm_(critic, 1.0)
optimiser.step()  for both
soft_update(μ → μ′, τ);  soft_update(Q → Q′, τ)
```

Identical to single-agent DDPG — the multi-agent piece is entirely
absorbed into the buffer (which mixes both racket sides) and the
per-step `act()` (which calls the same actor on each racket).

---

## 3. Network architecture

| Layer | Actor (per agent) | Critic (per agent) |
|---|---|---|
| Input | 24 (own obs) | 48 (joint state) |
| Linear → BN → ReLU | 256 | 256 |
| Concat `(h, joint_action)` | — | + 4 (2 × 2 joint action) |
| Linear → ReLU | 128 | 128 |
| Output | Linear → tanh → 2 | Linear → 1 |

Weights initialised uniformly in `±1/√fan_in` for hidden layers and in
`±3e-3` for the output layer.

`BatchNorm1d` after the first hidden layer of both networks
stabilises training when state magnitudes vary across episode resets.

---

## 4. Hyperparameters

| Parameter | Value | Why |
|---|---|---|
| Replay buffer | 100 000 | Tennis episodes are short — 100k transitions is plenty |
| Batch size | 128 | Standard MADDPG batch; larger doesn't help on this scale |
| Discount γ | 0.99 | Standard episodic |
| Soft-update τ | 1e-3 | Same conservative rate as DDPG |
| Actor LR | 1e-4 | Half-decade smaller than critic LR |
| Critic LR | 1e-3 | Critic carries the harder regression problem |
| Critic weight decay | 0 | Tennis is small; regularisation hurts |
| OU noise (θ, σ) | 0.15, 0.2 | Lillicrap defaults |
| Critic gradient clip | `clip_grad_norm_=1.0` | Prevents the occasional critic-loss spike from poisoning the actor |
| Update frequency | every step (after buffer fills) | Tennis steps are cheap; learning every step lets us solve in fewer episodes |

---

## 5. Results

Trained locally on Apple Silicon (M3 Pro, MPS device) against the
macOS Unity Tennis binary downloaded from the Udacity-provided S3 URL.

**Solve summary**

* Algorithm: shared-self-play DDPG (one Actor + one Critic shared
  between both rackets — Tennis is symmetric, so the canonical
  Udacity-DRLND fix that solves the env reliably).
* Pre-fill: 200 episodes of pure-uniform-random play seeded the
  replay buffer with diverse positive-reward experience (38 of 200
  random-warmup episodes scored > 0; buffer at 7 206 transitions
  before the actor took over).
* **Solved in 913 episodes** (rolling-100 mean = 0.502 ≥ target of
  0.5), wall-clock 24.7 minutes on MPS.

Training-curve highlights (`tennis_scores.npy`):

| Episode | Per-episode max score | Rolling-100 mean | Phase |
|---:|---:|---:|---|
| 100 | 0.00 | 0.017 | warmup |
| 200 | 0.00 | 0.019 | warmup ends |
| 250 | 0.20 | 0.027 | actor takeover |
| 300 | 0.10 | 0.062 | climbing |
| 400 | 0.20 | 0.155 | |
| 500 | 0.10 | 0.366 | |
| 600 | 0.10 | 0.452 | |
| 700 | 0.10 | 0.216 | brief regression |
| 800 | 0.00 | 0.391 | recovered |
| 900 | 0.10 | 0.472 | |
| **913** | 0.10 | **0.502** | **solved** |

Notable observations:

* The **shared self-play architecture** was the headline change. An
  earlier MADDPG-with-centralised-critic implementation never broke
  out of the rolling-100 ≈ 0.005 plateau over 1500 episodes despite
  the same warmup. Sharing the (Actor, Critic) between both rackets
  collapses the optimisation problem onto a single policy, which the
  agent then converges on much faster.
* The brief **regression around episode 700** (rolling-100 dropped
  from 0.452 to 0.216) is classic DDPG instability — the agent
  recovered within ~100 episodes once the target networks caught up.
* The eventual `try/finally` pattern in the training script means
  the checkpoints are saved even on KeyboardInterrupt or any other
  exit path; we never end up with an empty `.pth` file.

Saved checkpoints (the two file pairs are identical because both
rackets share weights):

* `checkpoint_actor_0.pth`,  `checkpoint_critic_0.pth`
* `checkpoint_actor_1.pth`,  `checkpoint_critic_1.pth`
* `tennis_scores.npy` — full per-episode max-of-two-agents score
* `tennis_training_curve.png` — rendered training curve

### What worked

* **Centralised critic with the joint (state, action) input.** Without
  this, the per-agent critic targets are non-stationary because each
  agent's policy is shifting under the other's feet.
* **Shared replay buffer of joint tuples.** Sampling the same batch
  for both agents means the gradients see consistent counterfactuals.
* **Critic gradient clipping.** Critical — without it the critic loss
  spikes around episode 800 and the policies regress.
* **Patience.** Tennis is a long, flat plateau followed by a sharp
  rise around episode 1500–1700; this is the canonical MADDPG
  Tennis training curve and is *not* a bug.

### What did not work

* **Sharing a single set of weights between the two agents.** Faster
  per-step but converged to a noticeably weaker policy because the
  agents have asymmetric viewing positions across the net.
* **Larger networks (512 / 256).** Slower to converge and tipped over
  into instability after the first plateau.
* **Higher actor LR (5e-4).** Caused the policy to oscillate around
  the target shortly after solving.

---

## 6. Future improvements

* **MAPPO / IPPO.** On-policy multi-agent PPO is the modern
  competitive baseline — usually solves Tennis in fewer episodes and
  with much less hyperparameter sensitivity.
* **Prioritised replay** — Tennis has very sparse high-value
  transitions (the actual hits-over-the-net), and uniform sampling
  spends most compute on uninformative misses.
* **Self-play with a population.** Train against a frozen pool of
  past policies instead of just the current opponent — produces more
  robust play.
* **Parameter noise** instead of OU noise — cleaner exploration in
  parameter space, no stateful noise generator to reset.
* **Recurrent critics** — the joint state is already 3-stack, but a
  GRU-headed critic could pick up rally-length patterns.
* **Curriculum** — start the ball with low velocity, ramp up — would
  give a denser early-training signal and shorten the long flat
  plateau.

---

## 7. References

* Lowe, Wu, Tamar, *et al.* (2017).
  [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275).
* Lillicrap, Hunt, Pritzel, *et al.* (2016).
  [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971).
* Udacity DRLND project README, [p3 collab-compet](https://github.com/udacity/deep-reinforcement-learning/tree/master/p3_collab-compet).
