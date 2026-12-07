"""
preprocess.py
Parses Groove MIDI files, extracts drum events, and builds fixed-length
sequences ready for LSTM training.

GM Drum Map (channel 9, note numbers):
  36 = Kick (Bass Drum 1)
  38 = Snare (Acoustic Snare)
  40 = Snare Rim (Electric Snare)
  42 = Hi-Hat Closed
  44 = Hi-Hat Pedal
  46 = Hi-Hat Open
  49 = Crash Cymbal 1
  51 = Ride Cymbal 1
  ...

We map every GM drum note to one of 9 instrument slots so the vocabulary
stays small enough for a beginner-friendly LSTM.
"""

import os
import json
import pickle
import numpy as np
import mido

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "dataset", "groove")
)
OUTPUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "outputs")
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEQUENCE_LENGTH = 32   # number of 16th-note steps per training window
STEP_RESOLUTION = 0.125  # 1/8 beat = one 16th-note at 120 BPM (0.125 s)

# Map GM drum MIDI notes → compact instrument index (0-based)
GM_DRUM_MAP = {
    35: 0, 36: 0,          # Bass / Kick
    38: 1, 40: 1,          # Snare
    37: 2,                 # Snare cross-stick
    42: 3, 44: 3,          # Hi-Hat closed / pedal
    46: 4,                 # Hi-Hat open
    49: 5, 57: 5,          # Crash
    51: 6, 59: 6,          # Ride
    41: 7, 43: 7, 45: 7,
    47: 7, 48: 7, 50: 7,   # Toms
    39: 8,                 # Clap / misc
}
NUM_INSTRUMENTS = 9        # size of multi-hot vector per time step

VOCAB_SIZE = 2 ** NUM_INSTRUMENTS  # 512 possible 9-bit drum states


def midi_to_steps(midi_path: str, resolution: float = STEP_RESOLUTION):
    """
    Convert a MIDI drum track into a list of multi-hot vectors.

    Each vector has length NUM_INSTRUMENTS; a 1 means that instrument fires
    on this time step.  Steps are quantised to `resolution` seconds.
    """
    try:
        mid = mido.MidiFile(midi_path)
    except Exception as exc:
        return None  # skip unreadable files

    # Collect all drum note-on events with absolute time in seconds
    events = []
    for track in mid.tracks:
        abs_time = 0.0
        tempo = 500000  # default 120 BPM in microseconds per beat
        ticks_per_beat = mid.ticks_per_beat or 480
        for msg in track:
            # advance time
            abs_time += mido.tick2second(msg.time, ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            # channel 9 (0-indexed) is drums in GM
            if msg.type == "note_on" and msg.velocity > 0 and msg.channel == 9:
                inst = GM_DRUM_MAP.get(msg.note)
                if inst is not None:
                    events.append((abs_time, inst))

    if not events:
        return None

    # Quantise to fixed-length grid
    total_time = events[-1][0] + resolution
    n_steps = max(1, int(total_time / resolution))
    grid = np.zeros((n_steps, NUM_INSTRUMENTS), dtype=np.uint8)

    for t, inst in events:
        step = int(t / resolution)
        if step < n_steps:
            grid[step, inst] = 1

    return grid


def grid_to_token(grid_row):
    """Convert a multi-hot row into a single integer token (0-511)."""
    val = 0
    for i, bit in enumerate(grid_row):
        val |= int(bit) << i
    return val


def token_to_grid(token):
    """Convert integer token back to a multi-hot array."""
    return np.array([(token >> i) & 1 for i in range(NUM_INSTRUMENTS)], dtype=np.uint8)


def build_sequences(steps, seq_len=SEQUENCE_LENGTH):
    """Slide a window over a step array to produce (X, y) integer pairs."""
    tokens = [grid_to_token(row) for row in steps]
    X, y = [], []
    for i in range(len(tokens) - seq_len):
        X.append(tokens[i: i + seq_len])
        y.append(tokens[i + seq_len])
    return X, y


def main():
    print(f"Scanning for MIDI files in: {DATASET_DIR}")

    midi_files = []
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.lower().endswith((".mid", ".midi")):
                midi_files.append(os.path.join(root, f))

    if not midi_files:
        print("No MIDI files found. Run download_dataset.py first.")
        return

    print(f"Found {len(midi_files)} MIDI files.")

    all_X, all_y = [], []
    processed = 0
    skipped = 0

    for path in midi_files:
        steps = midi_to_steps(path)
        if steps is None or len(steps) < SEQUENCE_LENGTH + 1:
            skipped += 1
            continue
        X, y = build_sequences(steps)
        all_X.extend(X)
        all_y.extend(y)
        processed += 1

    print(f"Processed: {processed} files | Skipped: {skipped} files")
    print(f"Total training sequences: {len(all_X)}")

    if not all_X:
        print("No sequences generated. Check your MIDI files.")
        return

    X_arr = np.array(all_X, dtype=np.int32)   # shape (N, seq_len)
    y_arr = np.array(all_y, dtype=np.int32)   # shape (N,)

    # Shuffle with fixed seed for reproducibility
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X_arr))
    X_arr, y_arr = X_arr[idx], y_arr[idx]

    # Train / validation split (90 / 10)
    split = int(0.9 * len(X_arr))
    X_train, X_val = X_arr[:split], X_arr[split:]
    y_train, y_val = y_arr[:split], y_arr[split:]

    # Save arrays
    np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUTPUT_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUTPUT_DIR, "y_val.npy"), y_val)

    # Save metadata
    meta = {
        "midi_files_found": len(midi_files),
        "files_processed": processed,
        "files_skipped": skipped,
        "total_sequences": len(all_X),
        "train_sequences": len(X_train),
        "val_sequences": len(X_val),
        "sequence_length": SEQUENCE_LENGTH,
        "vocab_size": VOCAB_SIZE,
        "num_instruments": NUM_INSTRUMENTS,
    }
    with open(os.path.join(OUTPUT_DIR, "dataset_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print("\nPreprocessing complete.")
    print(f"  Train sequences : {len(X_train)}")
    print(f"  Val sequences   : {len(X_val)}")
    print(f"  Vocabulary size : {VOCAB_SIZE}")
    print(f"Saved arrays to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
