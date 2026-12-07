"""
generate.py
Loads the trained LSTM model and generates new drum beat MIDI files.

Generation strategy:
  1. Pick a random seed sequence from the validation set.
  2. Sample the next token using temperature-scaled softmax (not argmax)
     so each run produces different output.
  3. Slide the window forward and repeat for the requested number of steps.
  4. Convert the generated token sequence back to a MIDI file.

Three compositions are generated with different temperature values to show
variation in rhythmic density and style.
"""

import os
import sys
import json
import numpy as np
import mido
from mido import MidiFile, MidiTrack, Message, MetaMessage

import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import token_to_grid, NUM_INSTRUMENTS, SEQUENCE_LENGTH

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_drum_model.keras")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
GEN_DIR    = os.path.join(BASE_DIR, "generated_music")
os.makedirs(GEN_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# MIDI settings
# ---------------------------------------------------------------------------

TICKS_PER_BEAT  = 480
BPM_DEFAULT     = 120
STEP_TICKS      = TICKS_PER_BEAT // 4   # 1 tick per 16th note

# GM drum note numbers for each instrument index
INST_TO_GM = {
    0: 36,   # Kick
    1: 38,   # Snare
    2: 37,   # Cross-stick
    3: 42,   # Hi-Hat closed
    4: 46,   # Hi-Hat open
    5: 49,   # Crash
    6: 51,   # Ride
    7: 45,   # Low Tom
    8: 39,   # Clap
}

SEED = 42


def sample_token(probabilities: np.ndarray, temperature: float = 1.0) -> int:
    """
    Temperature sampling: higher temperature → more random, more variation.
    Lower temperature → more conservative, closer to training data.
    """
    probs = probabilities.astype(np.float64)
    # Apply temperature by re-scaling log probabilities
    log_probs = np.log(probs + 1e-10) / temperature
    log_probs -= np.max(log_probs)   # numerical stability
    probs = np.exp(log_probs)
    probs /= probs.sum()
    return int(np.random.choice(len(probs), p=probs))


def generate_sequence(
    model: keras.Model,
    seed_tokens: list,
    n_steps: int = 128,
    temperature: float = 1.0,
) -> list:
    """Auto-regressively generate `n_steps` new drum tokens."""
    sequence = list(seed_tokens)
    for _ in range(n_steps):
        window = np.array(sequence[-SEQUENCE_LENGTH:], dtype=np.int32)[np.newaxis, :]
        probs  = model.predict(window, verbose=0)[0]
        token  = sample_token(probs, temperature)
        sequence.append(token)
    return sequence[SEQUENCE_LENGTH:]   # return only newly generated tokens


def tokens_to_midi(tokens: list, bpm: int = BPM_DEFAULT, output_path: str = "") -> str:
    """Convert a list of drum tokens to a playable MIDI file."""
    mid   = MidiFile(type=0, ticks_per_beat=TICKS_PER_BEAT)
    track = MidiTrack()
    mid.tracks.append(track)

    # Tempo meta message
    tempo = mido.bpm2tempo(bpm)
    track.append(MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(MetaMessage("track_name", name="AI Drum Beat", time=0))

    # Program change for drums (channel 9, program 0)
    track.append(Message("program_change", channel=9, program=0, time=0))

    for token in tokens:
        grid = token_to_grid(token)
        active_notes = [INST_TO_GM[i] for i, v in enumerate(grid) if v]

        if not active_notes:
            # Silence step — just advance time
            track.append(Message("note_off", channel=9, note=36, velocity=0, time=STEP_TICKS))
        else:
            # All note_ons at time=0, all note_offs at time=0, then advance STEP_TICKS on last
            for note in active_notes:
                track.append(Message("note_on", channel=9, note=note, velocity=100, time=0))
            for idx, note in enumerate(active_notes):
                delta = STEP_TICKS if idx == len(active_notes) - 1 else 0
                track.append(Message("note_off", channel=9, note=note, velocity=0, time=delta))

    track.append(MetaMessage("end_of_track", time=0))

    if output_path:
        mid.save(output_path)
    return output_path


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    print("Loading trained model…")
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Train first.")
        return

    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded.")

    # Load validation set for seed selection
    X_val = np.load(os.path.join(OUTPUT_DIR, "X_val.npy"))
    rng   = np.random.default_rng(SEED)

    compositions = [
        {
            "name": "drum_beat_1",
            "description": "Moderate groove — balanced kick/snare/hi-hat (temperature 0.8)",
            "temperature": 0.8,
            "bpm": 120,
            "steps": 128,
        },
        {
            "name": "drum_beat_2",
            "description": "Dense, busy pattern — high rhythmic complexity (temperature 1.2)",
            "temperature": 1.2,
            "bpm": 140,
            "steps": 128,
        },
        {
            "name": "drum_beat_3",
            "description": "Sparse, minimal pattern — low density groove (temperature 0.5)",
            "temperature": 0.5,
            "bpm": 90,
            "steps": 128,
        },
    ]

    metadata = []
    for comp in compositions:
        print(f"\nGenerating: {comp['name']} (temperature={comp['temperature']}, BPM={comp['bpm']})")
        seed_idx    = rng.integers(0, len(X_val))
        seed_tokens = X_val[seed_idx].tolist()

        tokens = generate_sequence(
            model,
            seed_tokens,
            n_steps=comp["steps"],
            temperature=comp["temperature"],
        )

        midi_path = os.path.join(GEN_DIR, f"{comp['name']}.mid")
        tokens_to_midi(tokens, bpm=comp["bpm"], output_path=midi_path)

        # Save token array so evaluate.py can compute pattern-level metrics
        token_cache = os.path.join(OUTPUT_DIR, f"{comp['name']}_tokens.npy")
        np.save(token_cache, np.array(tokens, dtype=np.int32))

        # Count active instruments for reporting
        inst_counts = {i: 0 for i in range(NUM_INSTRUMENTS)}
        for tok in tokens:
            grid = token_to_grid(tok)
            for i, v in enumerate(grid):
                inst_counts[i] += int(v)

        active_steps = sum(1 for tok in tokens if tok != 0)
        density = active_steps / len(tokens)

        metadata.append({
            "file": f"{comp['name']}.mid",
            "description": comp["description"],
            "temperature": comp["temperature"],
            "bpm": comp["bpm"],
            "total_steps": len(tokens),
            "active_steps": active_steps,
            "rhythmic_density": round(density, 3),
            "instrument_hit_counts": {
                "kick": inst_counts[0],
                "snare": inst_counts[1],
                "cross_stick": inst_counts[2],
                "hihat_closed": inst_counts[3],
                "hihat_open": inst_counts[4],
                "crash": inst_counts[5],
                "ride": inst_counts[6],
                "tom": inst_counts[7],
                "clap": inst_counts[8],
            },
        })
        print(f"  Saved: {midi_path}")
        print(f"  Density: {density:.1%}  |  Kick hits: {inst_counts[0]}  Snare: {inst_counts[1]}  HH: {inst_counts[3]}")

    # Save generation metadata
    gen_meta_path = os.path.join(OUTPUT_DIR, "generation_metadata.json")
    with open(gen_meta_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"\nGeneration metadata saved: {gen_meta_path}")
    print("All compositions generated successfully.")


if __name__ == "__main__":
    main()
