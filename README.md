# Pong AI

A neural network that learns to play Atari Pong using policy gradients (REINFORCE). It watches raw pixels, processes them into 80×80 difference frames, and learns to move the paddle.

## Setup

```bash
pip install tensorflow gymnasium[atari,accept-rom-license] numpy
```

Requires Python 3.10+.

## Usage

```bash
python pong.py              # train (headless)
python pong.py -r           # train with game window
python pong.py -s checkpoints          # save weights every 50 episodes
python pong.py -l checkpoints/pong_ep200.weights.h5   # resume from checkpoint
```

## Files

- `pong.py` — training loop, preprocessing, reward discounting
- `model.py` — CNN policy network (2 conv layers → dense → sigmoid)
