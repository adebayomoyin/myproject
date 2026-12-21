# Deep Q-Network (DQN) Agent for CartPole

Trains a reinforcement-learning agent to keep a pole balanced on a moving cart (OpenAI Gym `CartPole-v0`),
adapted from the TensorFlow Agents DQN tutorial.

## Approach
- **Q-network** – two hidden layers (128 and 64 units, ReLU, He initialisation) outputting a Q-value for each action (left/right).
- **Agent** – TF-Agents `DqnAgent` with the Adam optimiser (learning rate 0.001).
- **Replay buffer** – Reverb uniform replay table, batches of 32 two-step trajectories.
- **Training** – 8,500 iterations, evaluated every 1,000 iterations; average return plotted, and videos of the trained and random agents created.

## Changes in this version
- All hyperparameters set in one place (the learning rate and batch size were overwritten later in the notebook).
- Evaluation uses 10 episodes instead of 1,000, so training finishes much faster.
- Removed a duplicated, commented-out network definition.

## Known issue (December 2026)
This notebook does not currently run on Google Colab. It is built on the TF-Agents tutorial, which needs the
Reverb replay-buffer library and the old `gym` package. Reverb has no release for Colab's current Python version,
and `gym` fails to install, so the setup cell fails. A rewrite using `gymnasium` and a standard replay buffer is
planned.

## How to run
Open `cartpole_dqn.ipynb` in Google Colab (badge at the top) and run all cells. The first cell installs the dependencies.
