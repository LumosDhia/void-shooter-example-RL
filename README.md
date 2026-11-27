# Void Shooter: Example of Reinforcement Learning

**Objective**

- Show the parts of reinforcement learning (agent, environment, state, action, reward) in a game.
- Let an AI learn to play by itself with SARSA, using only rewards.

A pixel-art spaceship learns to clear a picture of blocks as fast as possible while dodging bombs and catching power-ups. It starts out playing at random and ends up clearing the picture in under 50 seconds. A built-in screen explains each part of the learning.

| Part | In the game |
|---|---|
| **Agent** | The spaceship. It decides what to do and learns from the rewards it gets. |
| **Environment** | The picture of 538 blocks in 38 columns, plus the falling bombs and power-ups. |
| **State** | What the ship sees: blocks above or beside it, the direction of the nearest blocks, bombs coming down, and power-ups it can catch. |
| **Actions** | Move left, move right, shoot, or wait. |
| **Rewards** | +1 per block destroyed, -0.3 for shooting an empty column, -0.05 per step, -8 when hit by a bomb, +5 per power-up, +20 when the picture is cleared. |

![Void Shooter gameplay](docs/screenshot.png)

![Explanation screen](docs/explanation.png)
