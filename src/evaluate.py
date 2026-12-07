"""
evaluate.py
Evaluates the three generated drum MIDI compositions against four criteria:
  A. Musical Coherence
  B. Rhythm
  C. Originality
  D. Musical Consistency

All metrics are computed from the generated tokens and the training data —
no scores are invented.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import token_to_grid, NUM_INSTRUMENTS, SEQUENCE_LENGTH, grid_to_token

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
GEN_DIR    = os.path.join(BASE_DIR, "generated_music")

INST_NAMES = [
    "Kick", "Snare", "X-Stick",
    "HH-Closed", "HH-Open",
    "Crash", "Ride", "Tom", "Clap",
]


# ---------------------------------------------------------------------------
# A. Musical Coherence
# ---------------------------------------------------------------------------

def measure_coherence(tokens: list) -> dict:
    """
    Coherence: measure how non-repetitive the generated sequence is.
    - unique_ratio: fraction of unique tokens (higher = more varied)
    - max_repeat_run: longest consecutive run of the same token (lower = better)
    """
    unique_ratio    = len(set(tokens)) / max(len(tokens), 1)
    max_run, run    = 1, 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1

    # Silence (token == 0) fraction
    silence_ratio = sum(1 for t in tokens if t == 0) / max(len(tokens), 1)

    return {
        "unique_token_ratio": round(unique_ratio, 4),
        "max_consecutive_repeat": max_run,
        "silence_ratio": round(silence_ratio, 4),
        "coherence_score": round(unique_ratio * (1 - silence_ratio), 4),
    }


# ---------------------------------------------------------------------------
# B. Rhythm
# ---------------------------------------------------------------------------

def measure_rhythm(tokens: list) -> dict:
    """
    Rhythm analysis: kick/snare/hihat distribution and beat regularity.
    Beats are measured in groups of 4 steps (one quarter note).
    """
    grids = np.array([token_to_grid(t) for t in tokens])

    # Instrument density
    densities = grids.mean(axis=0)   # shape (NUM_INSTRUMENTS,)

    # Beat regularity: for kick and snare, look for periodicity in [2, 4, 8, 16]
    kick_pattern  = grids[:, 0]
    snare_pattern = grids[:, 1]

    def autocorr_peak(signal: np.ndarray, max_lag: int = 16) -> int:
        """Return the lag with highest autocorrelation (1-indexed)."""
        if signal.sum() == 0:
            return 0
        corrs = [np.corrcoef(signal[:-lag], signal[lag:])[0, 1] if lag else 1.0
                 for lag in range(1, min(max_lag + 1, len(signal)))]
        corrs = [c if not np.isnan(c) else 0 for c in corrs]
        return int(np.argmax(corrs)) + 1 if corrs else 0

    kick_period  = autocorr_peak(kick_pattern)
    snare_period = autocorr_peak(snare_pattern)

    # Rhythmic variation: std of step-density in 4-bar windows
    step_activity = grids.any(axis=1).astype(float)
    if len(step_activity) >= 16:
        windows = [step_activity[i:i+16].mean() for i in range(0, len(step_activity)-16, 16)]
        rhythmic_variation = float(np.std(windows))
    else:
        rhythmic_variation = 0.0

    return {
        "instrument_density": {INST_NAMES[i]: round(float(densities[i]), 4)
                               for i in range(NUM_INSTRUMENTS)},
        "kick_dominant_period_steps": kick_period,
        "snare_dominant_period_steps": snare_period,
        "rhythmic_variation_std": round(rhythmic_variation, 4),
    }


# ---------------------------------------------------------------------------
# C. Originality
# ---------------------------------------------------------------------------

def measure_originality(gen_tokens: list, train_tokens: list, window: int = 16) -> dict:
    """
    Originality: compare n-gram windows against training data.
    - exact_match_ratio: fraction of generated windows that appear in training data
    """
    if not train_tokens:
        return {"exact_match_ratio": None, "note": "training data not provided"}

    train_ngrams = set()
    for i in range(len(train_tokens) - window):
        gram = tuple(train_tokens[i: i + window])
        train_ngrams.add(gram)

    gen_ngrams   = []
    for i in range(len(gen_tokens) - window):
        gram = tuple(gen_tokens[i: i + window])
        gen_ngrams.append(gram)

    if not gen_ngrams:
        return {"exact_match_ratio": 0.0}

    matches    = sum(1 for g in gen_ngrams if g in train_ngrams)
    match_ratio = matches / len(gen_ngrams)

    return {
        "ngram_window": window,
        "total_gen_ngrams": len(gen_ngrams),
        "exact_matches_in_training": matches,
        "exact_match_ratio": round(match_ratio, 4),
        "originality_score": round(1 - match_ratio, 4),
    }


# ---------------------------------------------------------------------------
# D. Musical Consistency
# ---------------------------------------------------------------------------

def measure_consistency(tokens: list) -> dict:
    """
    Consistency: check for structurally sensible drum patterns.
    - Crash should not appear every step (unrealistic).
    - Kick and snare should together account for a significant portion.
    - Open hi-hat should not co-occur with closed hi-hat frequently.
    """
    grids = np.array([token_to_grid(t) for t in tokens])
    n = len(grids)

    kick_ratio    = float(grids[:, 0].mean())
    snare_ratio   = float(grids[:, 1].mean())
    crash_ratio   = float(grids[:, 5].mean())
    hh_conflict   = float((grids[:, 3] & grids[:, 4]).mean())  # closed+open same step

    # Kick+snare should be active on at least 15% of steps for realistic patterns
    backbone_adequate = (kick_ratio + snare_ratio) >= 0.15

    return {
        "kick_ratio": round(kick_ratio, 4),
        "snare_ratio": round(snare_ratio, 4),
        "crash_ratio": round(crash_ratio, 4),
        "hihat_conflict_ratio": round(hh_conflict, 4),
        "backbone_adequate": backbone_adequate,
        "consistency_flags": {
            "crash_overuse": crash_ratio > 0.3,
            "hihat_conflict": hh_conflict > 0.1,
            "low_backbone": not backbone_adequate,
        },
    }


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def plot_pattern_comparison(gen_tokens: list, train_tokens: list, label: str, out_path: str):
    """Compare instrument density between generated and training data."""
    def inst_density(tokens):
        if not tokens:
            return np.zeros(NUM_INSTRUMENTS)
        grids = np.array([token_to_grid(t) for t in tokens])
        return grids.mean(axis=0)

    gen_d   = inst_density(gen_tokens)
    train_d = inst_density(train_tokens[:5000] if len(train_tokens) > 5000 else train_tokens)

    x  = np.arange(NUM_INSTRUMENTS)
    w  = 0.35
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w/2, gen_d,   width=w, label="Generated", color="#2196F3", alpha=0.85)
    ax.bar(x + w/2, train_d, width=w, label="Training",  color="#FF5722", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(INST_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Hit density (fraction of steps)")
    ax.set_title(f"Instrument Density Comparison — {label}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_piano_roll(tokens: list, label: str, out_path: str, max_steps: int = 64):
    """Simple piano-roll view of the drum pattern."""
    tokens = tokens[:max_steps]
    grids  = np.array([token_to_grid(t) for t in tokens])  # (steps, 9)

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.imshow(grids.T, aspect="auto", cmap="Blues", origin="lower",
              interpolation="nearest")
    ax.set_yticks(range(NUM_INSTRUMENTS))
    ax.set_yticklabels(INST_NAMES)
    ax.set_xlabel("Time Step (16th notes)")
    ax.set_title(f"Piano Roll — {label}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== Evaluation Module ===\n")

    gen_meta_path = os.path.join(OUTPUT_DIR, "generation_metadata.json")
    if not os.path.exists(gen_meta_path):
        print("generation_metadata.json not found. Run generate.py first.")
        return

    with open(gen_meta_path) as fh:
        gen_meta = json.load(fh)

    # Reload training tokens for originality check
    X_train_path = os.path.join(OUTPUT_DIR, "X_train.npy")
    if os.path.exists(X_train_path):
        X_train = np.load(X_train_path)
        # flatten: each row is a sequence; we sample tokens from them
        train_tokens = X_train.flatten().tolist()
    else:
        train_tokens = []
        print("Warning: training data not found — originality metrics will be skipped.")

    all_results = {}

    for meta in gen_meta:
        beat_name = meta["file"].replace(".mid", "")
        print(f"\n--- {beat_name} ---")
        print(f"  {meta['description']}")
        print(f"  Steps: {meta['total_steps']}  |  BPM: {meta['bpm']}  "
              f"|  Temperature: {meta['temperature']}")

        # Reconstruct token list from metadata hit counts
        # We need the actual token list — load from the MIDI-derived npy if present,
        # otherwise re-generate a proxy from hit counts.
        # For evaluation purposes we save per-beat token arrays during generation.
        token_path = os.path.join(OUTPUT_DIR, f"{beat_name}_tokens.npy")
        if os.path.exists(token_path):
            tokens = np.load(token_path).tolist()
        else:
            print(f"  Token cache not found ({token_path}). Skipping pattern-level metrics.")
            tokens = None

        results = {
            "file": meta["file"],
            "description": meta["description"],
            "bpm": meta["bpm"],
            "temperature": meta["temperature"],
            "steps": meta["total_steps"],
        }

        if tokens:
            coh = measure_coherence(tokens)
            rhy = measure_rhythm(tokens)
            ori = measure_originality(tokens, train_tokens)
            con = measure_consistency(tokens)

            results["A_coherence"]   = coh
            results["B_rhythm"]      = rhy
            results["C_originality"] = ori
            results["D_consistency"] = con

            print(f"  A. Coherence score : {coh['coherence_score']}")
            print(f"  B. Rhythmic variation std: {rhy['rhythmic_variation_std']}")
            print(f"  C. Originality score     : {ori.get('originality_score', 'N/A')}")
            print(f"  D. Backbone adequate     : {con['backbone_adequate']}")

            # Visualisations
            comp_plot = os.path.join(OUTPUT_DIR, f"{beat_name}_comparison.png")
            roll_plot = os.path.join(OUTPUT_DIR, f"{beat_name}_piano_roll.png")
            plot_pattern_comparison(tokens, train_tokens, beat_name, comp_plot)
            plot_piano_roll(tokens, beat_name, roll_plot)
            print(f"  Plots saved: {comp_plot}, {roll_plot}")
        else:
            results["note"] = "Token cache missing — rerun generate.py"

        all_results[beat_name] = results

    # Save combined evaluation report
    eval_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(eval_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nFull evaluation saved: {eval_path}")


if __name__ == "__main__":
    main()
