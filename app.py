"""
app.py — Streamlit interface for AI Drum Beat Generator.

Run with:
    streamlit run app.py
"""

import os
import sys
import io
import json
import tempfile

import numpy as np
import streamlit as st

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from preprocess import token_to_grid, NUM_INSTRUMENTS, SEQUENCE_LENGTH
from generate import generate_sequence, tokens_to_midi, sample_token

BASE_DIR   = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_drum_model.keras")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
GEN_DIR    = os.path.join(BASE_DIR, "generated_music")
os.makedirs(GEN_DIR, exist_ok=True)

INST_NAMES = ["Kick", "Snare", "X-Stick", "HH-Closed", "HH-Open",
              "Crash", "Ride", "Tom", "Clap"]

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI Drum Beat Generator", page_icon="🥁", layout="wide")

st.title("🥁 AI Drum Beat Generator")
st.caption("LSTM-based drum composition — trained on the Google Magenta Groove MIDI Dataset")

# ---------------------------------------------------------------------------
# Load model (cached so it only loads once)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    import tensorflow as tf
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_val_data():
    path = os.path.join(OUTPUT_DIR, "X_val.npy")
    if os.path.exists(path):
        return np.load(path)
    return None

model    = load_model()
val_data = load_val_data()

# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------
st.sidebar.header("Generation Settings")

n_bars      = st.sidebar.slider("Number of bars", 1, 8, 2)
bpm         = st.sidebar.slider("Tempo (BPM)", 60, 200, 120, step=5)
temperature = st.sidebar.slider("Temperature (creativity)", 0.3, 2.0, 1.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Temperature guide**  \n"
    "🔵 Low (0.3–0.7) → conservative  \n"
    "🟢 Mid (0.8–1.2) → balanced  \n"
    "🔴 High (1.3–2.0) → experimental"
)

# ---------------------------------------------------------------------------
# Generate button
# ---------------------------------------------------------------------------
n_steps = n_bars * 16   # 16 steps per bar (16th-note resolution)

if model is None:
    st.error("Trained model not found. Please run `python src/train.py` first.")
    st.stop()

if st.button("🎵 Generate Drum Beat", type="primary"):
    with st.spinner("Generating…"):
        # Pick a random seed from validation data
        rng = np.random.default_rng()
        if val_data is not None:
            seed_idx    = rng.integers(0, len(val_data))
            seed_tokens = val_data[seed_idx].tolist()
        else:
            seed_tokens = [0] * SEQUENCE_LENGTH

        tokens = generate_sequence(model, seed_tokens, n_steps=n_steps, temperature=temperature)

        # Build MIDI in memory
        tmp_path = os.path.join(GEN_DIR, "ui_generated.mid")
        tokens_to_midi(tokens, bpm=bpm, output_path=tmp_path)

    st.success(f"Generated {n_bars} bar(s) at {bpm} BPM (temperature={temperature})")

    # Download button
    with open(tmp_path, "rb") as fh:
        midi_bytes = fh.read()
    st.download_button(
        label="⬇️ Download MIDI",
        data=midi_bytes,
        file_name="ai_drum_beat.mid",
        mime="audio/midi",
    )

    # Piano roll display
    st.subheader("Generated Pattern (Piano Roll)")
    grids = np.array([token_to_grid(t) for t in tokens])  # (steps, 9)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.imshow(grids.T, aspect="auto", cmap="Blues", origin="lower", interpolation="nearest")
    ax.set_yticks(range(NUM_INSTRUMENTS))
    ax.set_yticklabels(INST_NAMES)
    ax.set_xlabel("Time Step (16th notes)")
    ax.set_title(f"AI Drum Beat — {n_bars} bar(s) @ {bpm} BPM")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Instrument hit counts
    st.subheader("Hit Statistics")
    hit_counts = grids.sum(axis=0).astype(int)
    cols = st.columns(NUM_INSTRUMENTS)
    for i, col in enumerate(cols):
        col.metric(INST_NAMES[i], hit_counts[i])

# ---------------------------------------------------------------------------
# Show pre-generated samples
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Pre-generated Samples")

gen_meta_path = os.path.join(OUTPUT_DIR, "generation_metadata.json")
if os.path.exists(gen_meta_path):
    with open(gen_meta_path) as fh:
        samples = json.load(fh)
    for s in samples:
        mid_path = os.path.join(GEN_DIR, s["file"])
        if os.path.exists(mid_path):
            with st.expander(f"🎵 {s['file']}"):
                st.write(f"**{s['description']}**")
                col1, col2, col3 = st.columns(3)
                col1.metric("BPM", s["bpm"])
                col2.metric("Temperature", s["temperature"])
                col3.metric("Rhythmic Density", f"{s['rhythmic_density']:.1%}")
                with open(mid_path, "rb") as fh:
                    st.download_button(
                        f"⬇️ Download {s['file']}",
                        data=fh.read(),
                        file_name=s["file"],
                        mime="audio/midi",
                        key=s["file"],
                    )
else:
    st.info("Run `python src/generate.py` to populate pre-generated samples.")

# ---------------------------------------------------------------------------
# Training history chart
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Model Training History")
hist_path = os.path.join(OUTPUT_DIR, "training_loss.png")
if os.path.exists(hist_path):
    st.image(hist_path, use_container_width=True)
else:
    st.info("Train the model first to see the loss curves.")
