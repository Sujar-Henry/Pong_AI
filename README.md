# Pong AI — Policy Gradient with a CNN

A reinforcement-learning agent that teaches itself to play **Atari Pong** using a convolutional neural network and the REINFORCE algorithm (vanilla policy gradient).

The network observes raw pixel frames, preprocesses them into 80 × 80 binary difference images, and outputs the probability of moving the paddle **up**. Over many episodes the agent gradually learns to rally and score against the built-in CPU opponent.

---

## How It Works

| Step | Detail |
|------|--------|
| **Observation** | Each 210 × 160 × 3 RGB frame is cropped, down-sampled to 80 × 80, and binarised. The *difference* between consecutive frames is fed to the network so it can perceive motion. |
| **Policy Network** | Two convolutional layers (16 and 32 filters) followed by a 256-unit dense layer and a sigmoid output. The single output represents the probability of moving up. |
| **Action Sampling** | A uniform random sample is compared against the up-probability; if lower the paddle moves up, otherwise down. |
| **Training** | After each episode the rewards are discounted (gamma = 0.99) and normalised. Per-step gradients are scaled by these advantages and accumulated over a batch of 10 episodes before a single RMSProp update. |

---

## Requirements

- **Python 3.10+**
- **TensorFlow 2.x**
- **Gymnasium** with Atari support
- **NumPy**

Install everything in one go:

```bash
pip install tensorflow gymnasium[atari,accept-rom-license] numpy
```

---

## Usage

### Train (headless — fastest)
```bash
python pong.py
```

### Train with live game window
```bash
python pong.py -r
```

### Save weight checkpoints
```bash
python pong.py -s checkpoints
```
Weights are saved every 50 episodes to the specified directory.

### Resume from a checkpoint
```bash
python pong.py -l checkpoints/pong_ep200.weights.h5
```

### All flags
| Flag | Description |
|------|-------------|
| `-r`, `--render` | Open a window showing the game in real time (slows training) |
| `-s`, `--save DIR` | Directory to save periodic weight checkpoints |
| `-l`, `--load FILE` | Path to a `.weights.h5` file to resume training from |

---

## Project Structure

```
├── pong.py      # Training loop, preprocessing, reward discounting
├── model.py     # CNN policy network definition
└── README.md
```

---

## Example Output

```
Episode     1  |  reward: -21
Episode     2  |  reward: -21
...
Episode    10  |  reward: -20
  ▸ Batch 1  |  avg reward: -20.70
```

As training progresses the average reward climbs from around −21 (losing every rally) toward 0 and eventually positive values.
