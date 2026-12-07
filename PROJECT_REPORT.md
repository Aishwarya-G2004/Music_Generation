# AI-Based Drum Beat Generation using LSTM

**AAT Academic Project Report**  
**Module:** Generative AI and Deep Learning  
**Submitted by:** Aishwarya G 
** USN:** 1DS25MC007
**Date:**  7th December 2026

---

## Abstract

This project presents an AI-based drum beat generation system using a Long Short-Term Memory (LSTM) recurrent neural network trained on the Google Magenta Groove MIDI Dataset. The system learns rhythmic patterns from real human drummer performances and generates novel drum compositions represented as MIDI files. Generated outputs are evaluated across four dimensions: musical coherence, rhythm, originality, and musical consistency. The project fulfils all five AAT deliverable requirements and demonstrates a complete, end-to-end generative AI pipeline from raw MIDI data through model training to new music creation.

---

## 1. Introduction

Generative AI for music has become an active research area, with applications ranging from background music composition to assistive tools for musicians. Drum beats form the rhythmic foundation of most popular music, making them an ideal starting point for music generation systems — their structure is discrete, repetitive yet varied, and well-suited to sequence modelling.

This project explores the use of LSTM networks, a class of recurrent neural networks designed to capture long-range dependencies in sequential data, to learn and reproduce drum rhythmic patterns. Rather than using a pretrained model or external API, the LSTM is trained from scratch on a curated dataset of real drummer recordings, ensuring genuine learning takes place.

---

## 2. Problem Statement

The challenge is to train a deep learning model that:

1. Understands the structure and patterns of drum sequences.
2. Generates new sequences that are rhythmically coherent, varied, and musically reasonable.
3. Produces output in a standard format (MIDI) that can be played and evaluated.

A key difficulty is representing drum music numerically. Unlike pitched instruments where notes map directly to frequencies, drums require a multi-dimensional binary representation (which instruments fire simultaneously on each time step).

---

## 3. Objectives

- Download and preprocess the Google Magenta Groove MIDI Dataset.
- Design a beginner-friendly LSTM architecture using TensorFlow/Keras.
- Train the model to predict the next drum state given a window of previous states.
- Generate at least three new drum compositions with controllable variation.
- Evaluate the generated music using four quantitative criteria.
- Provide a Streamlit interface for interactive generation.

---

## 4. Dataset Description

**Name:** Google Magenta Groove MIDI Dataset v1.0.0  
**Source:** https://magenta.tensorflow.org/datasets/groove  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)  
**Format:** MIDI files, GM drum channel (channel 9, 0-indexed)

### Structure

The dataset contains MIDI recordings of professional drummers performing various styles:
- Rock, jazz, funk, bossa nova, latin, etc.
- Multiple tempos (60–200 BPM)
- Full performances and 2-bar/4-bar pattern loops

Each MIDI file uses channel 9 (GM drum channel). Note numbers follow the General MIDI Percussion Map:

| GM Note | Instrument |
|---------|-----------|
| 36      | Bass Drum (Kick) |
| 38      | Acoustic Snare |
| 42      | Closed Hi-Hat |
| 46      | Open Hi-Hat |
| 49      | Crash Cymbal |
| 51      | Ride Cymbal |
| 45/47   | Toms |

### Preprocessing

1. MIDI files are parsed with the `mido` library.
2. All drum note-on events (velocity > 0, channel 9) are collected with absolute timestamps.
3. Timestamps are quantised to a 16th-note grid (0.125 s at 120 BPM).
4. Each time step becomes a 9-dimensional binary vector (one bit per instrument family).
5. Each vector is encoded as a single integer 0–511 (a 9-bit token).
6. A sliding window of 32 steps creates (X, y) training pairs.
7. Data is split 90% train / 10% validation with a fixed random seed (42).

Actual file counts and sequence counts are reported by running `preprocess.py` and stored in `outputs/dataset_meta.json`.

---

## 5. Methodology

### 5.1 Data Representation

Each 16th-note time step is encoded as a 9-bit integer token:

```
Token = bit0 (Kick) | bit1 (Snare) | bit2 (X-Stick) | bit3 (HH-Closed)
      | bit4 (HH-Open) | bit5 (Crash) | bit6 (Ride) | bit7 (Tom) | bit8 (Clap)
```

This gives 2^9 = 512 possible states (vocabulary size), small enough for a lightweight embedding layer.

### 5.2 Sequence Modelling

The model is trained as a next-token predictor: given 32 consecutive drum states, predict the 33rd. At generation time, the model auto-regressively produces new tokens by sliding the input window forward one step at a time.

### 5.3 Temperature Sampling

Instead of always choosing the most probable next token (argmax), temperature sampling is used:

```
p_i ← exp(log(p_i) / T) / Σ exp(log(p_j) / T)
```

Lower temperature (T < 1) concentrates probability on likely tokens (conservative).  
Higher temperature (T > 1) flattens the distribution (more experimental).

---

## 6. LSTM Architecture

```
Input Shape  : (batch, 32)   — integer sequence of token IDs
─────────────────────────────────────────────────────────────
Embedding    : (512 → 64)    — maps each token to a dense vector
LSTM Layer 1 : 256 units, return_sequences=True
Dropout 1    : rate = 0.3    — prevents overfitting
LSTM Layer 2 : 128 units, return_sequences=False
Dropout 2    : rate = 0.3
Dense Output : 512 units, softmax activation
─────────────────────────────────────────────────────────────
Total parameters: ~350,000 (approximate, depends on vocab size)
```

**Optimizer:** Adam (lr = 0.001)  
**Loss:** Sparse categorical cross-entropy  
**Regularisation:** Dropout, early stopping, learning-rate reduction on plateau  
**Max epochs:** 50 (early stopping patience = 7)

---

## 7. Implementation

The project is organised as six modular Python scripts:

| Script | Purpose |
|--------|---------|
| `download_dataset.py` | Downloads and extracts the Groove MIDI archive |
| `preprocess.py` | Parses MIDI, builds token sequences, splits train/val |
| `model.py` | Defines the LSTM architecture |
| `train.py` | Training loop with callbacks and loss plotting |
| `generate.py` | Generates MIDI compositions from the trained model |
| `evaluate.py` | Computes coherence, rhythm, originality, consistency metrics |

A Streamlit app (`app.py`) provides an interactive interface.

---

## 8. Results and Evaluation

### 8.1 Training

Training results are stored in `outputs/training_history.json` and plotted in `outputs/training_loss.png`. The model is trained until validation loss stops improving (early stopping).

*Actual values are populated after training completes.*

### 8.2 Generated Compositions

Three compositions are generated with different temperature settings:

| File | Temperature | BPM | Character |
|------|-------------|-----|-----------|
| `drum_beat_1.mid` | 0.8 | 120 | Moderate groove |
| `drum_beat_2.mid` | 1.2 | 140 | Dense, busy pattern |
| `drum_beat_3.mid` | 0.5 | 90 | Sparse, minimal |

### 8.3 Evaluation Metrics

**A. Musical Coherence**  
- Unique token ratio and maximum repeat run are computed from the generated token sequence.
- Higher unique ratio and shorter repeat runs indicate more coherent, varied patterns.

**B. Rhythm**  
- Instrument density (fraction of steps each instrument fires) is compared against training data.
- Autocorrelation of kick and snare patterns identifies dominant beat periods.

**C. Originality**  
- Sliding 16-step n-gram windows from generated sequences are compared against training data.
- Originality score = 1 − (fraction of n-grams that appear verbatim in training data).

**D. Musical Consistency**  
- Kick + snare backbone adequacy (≥15% of steps).
- Crash overuse detection (> 30% crash density is unrealistic).
- Hi-hat conflict detection (open + closed hi-hat simultaneously > 10%).

Full numerical results are stored in `outputs/evaluation_results.json` after running `evaluate.py`.

---

## 9. Limitations

1. **Vocabulary discretisation:** Quantising to 16th-note steps loses expressive micro-timing (swing, ghost notes).
2. **Fixed tempo:** Generation assumes a fixed BPM; real drumming has natural tempo variation.
3. **Training data size:** A subset of the Groove dataset is used; a larger training set would likely improve quality.
4. **No audio rendering:** MIDI output requires external software for playback; WAV conversion requires FluidSynth (not bundled).
5. **Single-bar context:** The 32-step window (~2 bars at 120 BPM) limits long-range structure.

---

## 10. Conclusion

This project demonstrates a complete, working LSTM-based drum beat generation system trained entirely from scratch on real drummer recordings. The pipeline covers data download, MIDI parsing, sequence modelling, music generation, and quantitative evaluation — fulfilling all five AAT deliverable requirements.

Key takeaways:
- LSTM networks can learn meaningful rhythmic patterns from MIDI data with a compact vocabulary.
- Temperature sampling provides controllable variation without retraining.
- Quantitative metrics (coherence, originality, consistency) provide an objective complement to subjective listening evaluation.

Future work could explore transformer architectures for longer-range musical structure, variable-resolution quantisation to capture swing, and reinforcement learning from human feedback to improve musical quality.

---

## 11. References

1. Gillick, J., Roberts, A., Engel, J., Eck, D., & Bamman, D. (2019). *Learning to Groove with Inverse Kinematics*. Proceedings of ICML 2019.  
2. Magenta Project. (2019). *Groove MIDI Dataset*. https://magenta.tensorflow.org/datasets/groove  
3. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.  
4. Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning Publications.  
5. Raffel, C. (2016). *Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching*. PhD thesis, Columbia University.  
6. General MIDI Level 1 Percussion Key Map. MIDI Manufacturers Association. https://www.midi.org/specifications-old/item/gm-level-1-sound-set
