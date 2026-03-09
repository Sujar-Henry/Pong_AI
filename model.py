"""
CNN policy network for the Pong agent.

Takes a preprocessed 80x80x1 difference frame and outputs a single
probability representing the likelihood of moving the paddle up.
"""

import tensorflow as tf


def build_model() -> tf.keras.Model:
    """Build and return the policy network."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(80, 80, 1)),
        tf.keras.layers.Conv2D(16, kernel_size=8, strides=4, activation="relu"),
        tf.keras.layers.Conv2D(32, kernel_size=4, strides=2, activation="relu"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    return model
