"""
train.py
Trains the LSTM drum model on the preprocessed Groove MIDI sequences.

Outputs:
  models/lstm_drum_model.keras     — final saved model
  outputs/training_loss.png        — training + validation loss curves
  outputs/training_history.json    — raw loss/accuracy numbers

Usage:
  python src/train.py                      # full dataset
  python src/train.py --subset 25000       # quick run with 25K sequences
"""

import os
import sys
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(__file__))
from model import build_model, VOCAB_SIZE, SEQUENCE_LENGTH

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH   = os.path.join(MODEL_DIR, "lstm_drum_model.keras")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "training_history.json")
LOSS_PLOT    = os.path.join(OUTPUT_DIR, "training_loss.png")

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

BATCH_SIZE = 64
EPOCHS     = 20
PATIENCE   = 3           # early-stopping patience
SEED       = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


def load_data(subset: int = 0):
    X_train = np.load(os.path.join(OUTPUT_DIR, "X_train.npy"))
    X_val   = np.load(os.path.join(OUTPUT_DIR, "X_val.npy"))
    y_train = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))
    y_val   = np.load(os.path.join(OUTPUT_DIR, "y_val.npy"))

    if subset and subset < len(X_train):
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X_train), size=subset, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]
        print(f"Using subset: {subset} training sequences")

    # Cap validation at 5000 for speed
    if len(X_val) > 5000:
        X_val, y_val = X_val[:5000], y_val[:5000]

    print(f"Train: {X_train.shape}  Val: {X_val.shape}")
    return X_train, X_val, y_train, y_val


def plot_history(history):
    """Save training/validation loss and accuracy plots."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["loss"],     label="Train Loss",  color="#2196F3")
    axes[0].plot(history["val_loss"], label="Val Loss",    color="#FF5722", linestyle="--")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Cross-Entropy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["accuracy"],     label="Train Acc", color="#4CAF50")
    axes[1].plot(history["val_accuracy"], label="Val Acc",   color="#FF9800", linestyle="--")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(LOSS_PLOT, dpi=150)
    plt.close()
    print(f"Loss plot saved: {LOSS_PLOT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subset", type=int, default=0,
        help="Limit training to this many sequences (0 = use all)"
    )
    args = parser.parse_args()

    print("=== LSTM Drum Beat Model — Training ===\n")

    X_train, X_val, y_train, y_val = load_data(subset=args.subset)

    model = build_model(vocab_size=VOCAB_SIZE, seq_len=SEQUENCE_LENGTH)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-5, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(HISTORY_PATH, "w") as fh:
        json.dump(hist_dict, fh, indent=2)
    print(f"Training history saved: {HISTORY_PATH}")

    plot_history(hist_dict)

    best_val = min(hist_dict["val_loss"])
    best_ep  = hist_dict["val_loss"].index(best_val) + 1
    print(f"\nBest val_loss = {best_val:.4f} at epoch {best_ep}")
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
