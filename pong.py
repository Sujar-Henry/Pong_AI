"""
Training script for a Pong-playing reinforcement learning agent.

The agent uses a small CNN policy network and learns via the REINFORCE
algorithm (vanilla policy gradient) on the Atari Pong environment.
"""

import os
import argparse
import numpy as np
import tensorflow as tf
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

from model import build_model

# ── Hyperparameters ──────────────────────────────────────────────────────────
BATCH_SIZE = 10          # episodes per parameter update
LEARNING_RATE = 1e-3
DISCOUNT_FACTOR = 0.99
SAVE_EVERY = 50          # save weights every N episodes


# ── Helpers ──────────────────────────────────────────────────────────────────
def preprocess(frame: np.ndarray) -> np.ndarray:
    """Crop, downsample, and binarise a 210x160x3 Atari frame → (1,80,80,1)."""
    frame = frame[35:195]           # crop scoreboard
    frame = frame[::2, ::2, 0]     # downsample 2x, keep one channel
    frame[(frame == 144) | (frame == 109)] = 0
    frame[frame != 0] = 1
    return frame.astype(np.float32)[np.newaxis, :, :, np.newaxis]


def discounted_rewards(rewards: list[float], gamma: float) -> np.ndarray:
    """Compute normalised, discounted rewards (reset on each score)."""
    disc = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        if rewards[t] != 0:        # reset on score
            running = 0.0
        running = rewards[t] + gamma * running
        disc[t] = running
    disc -= disc.mean()
    std = disc.std()
    if std > 0:
        disc /= std
    return disc


# ── Main training loop ──────────────────────────────────────────────────────
def main(load_path: str | None, save_dir: str | None, render: bool) -> None:
    policy = build_model()
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=LEARNING_RATE)

    # Optionally load existing weights
    if load_path is not None:
        policy.load_weights(load_path)
        print(f"Loaded weights from {load_path}")

    render_mode = "human" if render else None
    env = gym.make("ALE/Pong-v5", render_mode=render_mode)

    episode = 0
    batch_grads: list[list[tf.Tensor]] | None = None
    batch_rewards: list[float] = []

    while True:
        obs, _ = env.reset()
        prev_frame = np.zeros((1, 80, 80, 1), dtype=np.float32)
        ep_grads: list[list[tf.Tensor]] = []
        ep_rewards: list[float] = []
        done = False

        while not done:
            # Difference frame as input
            cur_frame = preprocess(obs)
            x = cur_frame - prev_frame
            prev_frame = cur_frame

            # Forward pass + sample action
            with tf.GradientTape() as tape:
                prob_up = policy(x, training=True)          # shape (1,1)
                sample = np.random.uniform()
                if sample < prob_up.numpy()[0, 0]:
                    action = 2          # UP
                    label = 1.0
                else:
                    action = 3          # DOWN
                    label = 0.0

                # Cross-entropy loss (negative because we *add* reward-weighted grads)
                loss = -(label * tf.math.log(prob_up + 1e-7)
                         + (1.0 - label) * tf.math.log(1.0 - prob_up + 1e-7))

            grads = tape.gradient(loss, policy.trainable_variables)
            ep_grads.append(grads)

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_rewards.append(float(reward))
            done = terminated or truncated

        # ── End of episode ───────────────────────────────────────────────
        episode += 1
        disc = discounted_rewards(ep_rewards, DISCOUNT_FACTOR)

        # Reward-weight the per-step gradients and sum them for this episode
        ep_total = [tf.zeros_like(v) for v in policy.trainable_variables]
        for t, g in enumerate(ep_grads):
            for i, grad in enumerate(g):
                if grad is not None:
                    ep_total[i] = ep_total[i] + disc[t] * grad

        # Accumulate into batch
        if batch_grads is None:
            batch_grads = ep_total
        else:
            batch_grads = [bg + eg for bg, eg in zip(batch_grads, ep_total)]
        batch_rewards.append(sum(ep_rewards))

        print(f"Episode {episode:>5d}  |  reward: {sum(ep_rewards):+.0f}")

        # ── Parameter update every BATCH_SIZE episodes ───────────────────
        if episode % BATCH_SIZE == 0:
            # Average gradients over the batch
            avg_grads = [g / BATCH_SIZE for g in batch_grads]
            optimizer.apply_gradients(zip(avg_grads, policy.trainable_variables))
            avg_r = sum(batch_rewards) / len(batch_rewards)
            print(f"  ▸ Batch {episode // BATCH_SIZE}  |  avg reward: {avg_r:+.2f}")
            batch_grads = None
            batch_rewards = []

        # ── Save weights ─────────────────────────────────────────────────
        if save_dir and episode % SAVE_EVERY == 0:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"pong_ep{episode}.weights.h5")
            policy.save_weights(path)
            print(f"  ▸ Saved weights → {path}")

    env.close()


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a policy-gradient agent on Pong.")
    parser.add_argument("-r", "--render", action="store_true", help="render the game (slower)")
    parser.add_argument("-l", "--load", default=None, help="path to saved .weights.h5 file")
    parser.add_argument("-s", "--save", default=None, help="directory to save weight checkpoints")
    args = parser.parse_args()
    main(load_path=args.load, save_dir=args.save, render=args.render)