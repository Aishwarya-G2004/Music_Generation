# AI Drum Beat Generator
**LSTM-based Generative AI — AAT Academic Project**

A complete drum beat generation system trained on the [Google Magenta Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove).  
The model learns rhythmic patterns from real drummer performances and generates new drum compositions.

---

## Quick Start

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Download the Groove MIDI Dataset
```bash
python src/download_dataset.py
```
Downloads the full Groove MIDI-only archive (~55 MB) to `dataset/groove/`.

### 3. Preprocess MIDI files
```bash
python src/preprocess.py
```
Parses every MIDI file, extracts drum events, quantises to 16th-note steps, and saves NumPy arrays to `outputs/`.

### 4. Train the LSTM model
```bash
python src/train.py
```
- Trains for up to 50 epochs with early stopping.
- Saves the best model to `models/lstm_drum_model.keras`.
- Saves `outputs/training_loss.png`.

### 5. Generate drum compositions
```bash
python src/generate.py
```
Produces three MIDI files in `generated_music/`:
- `drum_beat_1.mid` — Moderate groove, temperature 0.8, 120 BPM
- `drum_beat_2.mid` — Dense pattern, temperature 1.2, 140 BPM
- `drum_beat_3.mid` — Sparse pattern, temperature 0.5, 90 BPM

### 6. Evaluate the generated music
```bash
python src/evaluate.py
```
Saves evaluation metrics and comparison plots to `outputs/`.

### 7. Launch the Streamlit interface (optional)
```bash
streamlit run app.py
```

---

## Project Structure

```
AI-Drum-Beat-Generator/
├── dataset/groove/          ← downloaded MIDI files
├── models/                  ← saved Keras model
├── generated_music/         ← output MIDI files
├── outputs/                 ← plots, training history, evaluation JSON
├── src/
│   ├── download_dataset.py  ← downloads Groove dataset
│   ├── preprocess.py        ← MIDI parsing + sequence building
│   ├── model.py             ← LSTM architecture
│   ├── train.py             ← training loop
│   ├── generate.py          ← music generation
│   └── evaluate.py          ← evaluation metrics
├── notebooks/
│   └── experimentation.ipynb
├── app.py                   ← Streamlit UI
├── requirements.txt
└── PROJECT_REPORT.md
```

---

## Model Architecture

```
Input (seq_len=32 integer tokens)
  → Embedding(512, 64)
  → LSTM(256, return_sequences=True)
  → Dropout(0.3)
  → LSTM(128)
  → Dropout(0.3)
  → Dense(512, softmax)
```

Each token represents one 16th-note time step encoded as a 9-bit integer  
(one bit per drum instrument: Kick, Snare, X-Stick, HH-Closed, HH-Open, Crash, Ride, Tom, Clap).

---

## Evaluation Criteria

| Criterion | Metric |
|---|---|
| A. Musical Coherence | Unique token ratio, max repeat run |
| B. Rhythm | Instrument density, beat autocorrelation, variation std |
| C. Originality | n-gram overlap vs training data |
| D. Musical Consistency | Backbone presence, crash overuse, hi-hat conflict |

---

## Dataset

**Google Magenta Groove MIDI Dataset v1.0.0**  
Source: https://magenta.tensorflow.org/datasets/groove  
License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset contains MIDI recordings of human drummers playing various styles
(rock, jazz, funk, latin, etc.) at multiple tempos.

---

## Playback

Generated `.mid` files can be opened with:
- **Windows Media Player** (Windows)
- **GarageBand** (macOS)
- **MuseScore** (cross-platform, free)
- **VLC** (cross-platform, free)
- Any DAW (Ableton, FL Studio, Reaper, etc.)
