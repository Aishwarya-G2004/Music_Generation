"""
model.py
Defines the LSTM-based drum beat generation model.

Architecture:
  Embedding → LSTM(256) → Dropout(0.3) → LSTM(128) → Dropout(0.3)
  → Dense(vocab_size, softmax)

The model learns a probability distribution over the next drum state
(one of 512 possible 9-instrument combinations).
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


SEQUENCE_LENGTH = 32
VOCAB_SIZE = 512          # 2^9 drum-state tokens
EMBED_DIM = 64            # embedding dimension
LSTM1_UNITS = 256
LSTM2_UNITS = 128
DROPOUT_RATE = 0.3
LEARNING_RATE = 0.001


def build_model(
    vocab_size: int = VOCAB_SIZE,
    seq_len: int = SEQUENCE_LENGTH,
    embed_dim: int = EMBED_DIM,
    lstm1_units: int = LSTM1_UNITS,
    lstm2_units: int = LSTM2_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = LEARNING_RATE,
) -> keras.Model:
    """
    Build and compile the LSTM drum model.

    Input  : integer sequence of length seq_len (token IDs 0–511)
    Output : probability distribution over vocab_size drum states
    """
    inputs = keras.Input(shape=(seq_len,), name="drum_sequence")

    # Embedding maps each integer token to a dense vector
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="embedding")(inputs)

    # First LSTM layer — return_sequences=True feeds each step to the next layer
    x = layers.LSTM(lstm1_units, return_sequences=True, name="lstm_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)

    # Second LSTM layer — only the final hidden state is passed forward
    x = layers.LSTM(lstm2_units, return_sequences=False, name="lstm_2")(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)

    # Dense output: one logit per possible drum state
    outputs = layers.Dense(vocab_size, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="LSTM_DrumBeat")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def print_summary():
    model = build_model()
    model.summary()


if __name__ == "__main__":
    print_summary()
