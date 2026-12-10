# Mind-Driven Robot

A LEGO SPIKE Prime robot driven by brain signals. A NeuroSky MindWave Mobile 2 headset streams EEG to an Arduino Nano 33 BLE Sense Rev2. The Arduino broadcasts the attention level and eye blinks over BLE, and the SPIKE Prime hub (running Pybricks) turns them into motion:

- **Attention sets speed.** Above 30, speed rises linearly up to 400 mm/s at attention 100. At 30 or below, the robot stops.
- **A blink reverses direction.** The hub beeps and its light turns red (forward) or blue (reverse).

```
MindWave Mobile 2 ──Bluetooth Classic──▶ HC-05 ──UART 57600──▶ Nano 33 BLE Sense Rev2 ──BLE broadcast, ch 2──▶ SPIKE Prime (Pybricks)
```

## Files

| Path | Runs on | Created | Final version | What it does |
|---|---|---|---|---|
| [`arduino/mindwave_spike_ei/mindwave_spike_ei.ino`](arduino/mindwave_spike_ei/mindwave_spike_ei.ino) | Nano 33 BLE Sense Rev2 | Mar 20 | Mar 23 | Parses ThinkGear packets from the HC-05, detects blinks from raw EEG, broadcasts attention + blink count to the hub, and prints 13-column CSV over USB |
| [`spike/spike_focus_driver.py`](spike/spike_focus_driver.py) | SPIKE Prime hub (Pybricks) | Mar 21 | Mar 23 | Focus Driver: reads the broadcast and drives a `DriveBase` |
| [`arduino/hc05_at_setup/hc05_at_setup.ino`](arduino/hc05_at_setup/hc05_at_setup.ino) | Nano 33 BLE Sense Rev2 | Mar 23 | Mar 23 | One-time helper to configure the HC-05 to auto-connect to the MindWave |
| [`ml/`](ml/) | PC (Python 3) | Mar 20 | Mar 27 | Recording, training and scoring for the 4-state focus classifier (see below) |
| [`project-intro.html`](project-intro.html) | Any browser | | | Project introduction slides (17 slides; arrow keys to move, F for full screen). Images are in `project-intro_media/` |

## Hardware

- NeuroSky MindWave Mobile 2
- HC-05 Bluetooth Classic module (configured as master, bound to the headset)
- Arduino Nano 33 BLE Sense Rev2
- LEGO SPIKE Prime hub with Pybricks firmware, two drive motors

### Wiring (HC-05 → Nano)

| HC-05 | Nano 33 |
|---|---|
| VCC | 5V (power the Nano over USB; 3.3V caused dropouts) |
| GND | GND |
| TX | D0 (RX1) |
| RX | D1 (TX1), optional |

The Nano 33's pins are 3.3V only. The common HC-05 breakout board has its own regulator and sends 3.3V on TX even when powered from 5V; if yours sends 5V, add a voltage divider on HC-05 TX → D0. The Nano's 5V pin carries power only while the Nano is on USB. If it measures 0V, check that the board's VUSB solder jumper is closed.

### SPIKE Prime

| Port | Motor |
|---|---|
| C | Right drive motor |
| D | Left drive motor |

Wheel diameter 56 mm, axle track 112 mm. Change `WHEEL_DIAMETER` and `AXLE_TRACK` in `spike_focus_driver.py` to match your build.

## Setup

1. **HC-05 (once):** follow the steps at the top of `hc05_at_setup.ino` to bind the HC-05 to your headset's Bluetooth address.
2. **Arduino:** open `arduino/mindwave_spike_ei/` in the Arduino IDE, select the *Arduino Mbed OS Nano Boards → Nano 33 BLE* core, and upload. The sketch uses the Mbed `BLE` API that ships with that core, so no extra libraries are needed.
3. **SPIKE Prime:** install Pybricks firmware on the hub, open [code.pybricks.com](https://code.pybricks.com), load `spike/spike_focus_driver.py`, and run it.
4. Put the headset on and wet the forehead sensor and ear clip. The Nano's LED is blue while the signal is poor. The Arduino broadcasts only when signal quality is 10 or lower (0 is best). Until then, it sends zeros and the robot stays still.

## BLE payload (Pybricks broadcast, channel 2)

| Index | Value | Encoding |
|---|---|---|
| `data[0]` | Attention × 100 | int16; the hub divides by 100.0 |
| `data[1]` | Blink count in the last second | int16 |

## Serial monitor (115200 baud)

| Key | Action |
|---|---|
| `c` | Toggle CSV output (on by default) |
| `d` | Toggle debug output |
| `r` | Reset the timestamp |
| `b` | Toggle the BLE broadcast |
| `t` | Print the peak raw EEG value, for tuning `BLINK_THRESHOLD` (default 500) |

CSV columns: `timestamp_ms, delta, theta, lo-alpha, hi-alpha, lo-beta, hi-beta, lo-gamma, mid-gamma, attention, meditation, signal, blink`.

## Focus classifier (`ml/`)

A model that scores each one-second EEG sample from 0 to 3:

| Score | State | Filename prefix |
|---|---|---|
| 0 | Relaxed | `relaxed` |
| 1 | Distracted | `distracted` |
| 2 | Focused with distraction | `focuseddist` |
| 3 | Fully focused | `focused` |

Features are built from the eight EEG bands: raw, log and relative band powers, band ratios (theta/beta, alpha/beta, engagement index and others), 3-second rolling means and spreads of those ratios, and attention and meditation z-scores within each session. The headset's raw attention and meditation values are not used as features. Rows with poor signal (`signal > 0`) or strong blinks (`blink > 2`) are dropped before training and scoring. In phase 1, Gradient Boosting scored best at 72.7% test accuracy (SVM 71.2%, Logistic Regression 70.4%, Random Forest 69.2%, KNN 65.1%).

The classifier was trained and tested offline. It does **not** drive the robot yet: the live loop uses the headset's own attention value. The TFLite model was exported but never run on the Nano. It expects the engineered features above, and the rolling and per-session ones need past samples, so running it live needs either that feature code on the Nano or a PC bridge that computes the features.

| Script | Created | Final version | What it does |
|---|---|---|---|
| [`record_eeg.py`](ml/record_eeg.py) | Mar 20 | Mar 20 | Saves the Arduino's CSV stream to `recordings/<label>_<date>_<time>.csv` |
| [`eeg_focus_scorer.py`](ml/eeg_focus_scorer.py) | Mar 22 | Mar 22 | Trains and compares five scikit-learn models, keeps the best, saves `eeg_focus_model.pkl` |
| [`eeg_train_compare.py`](ml/eeg_train_compare.py) | Mar 27 | Mar 27 | Gradient Boosting vs a TensorFlow network; saves `eeg_focus_model.pkl`, a `.keras` model, and a 22 KB `eeg_focus_model.tflite` plus its scaler, meant for the Nano 33 |
| [`eeg_predict.py`](ml/eeg_predict.py) | Mar 22 | Mar 22 | Scores a new recording with a saved `.pkl` model (batch, or row by row with `--live`) |
| [`eeg_dashboard.py`](ml/eeg_dashboard.py) | Mar 22 | Mar 22 | Browser dashboard at http://localhost:5000 that replays a recording and shows the focus score live |

### Workflow

```bash
pip install -r ml/requirements.txt

# 1. Record labelled sessions (CSV mode on, Nano on COM8 here)
python ml/record_eeg.py --port COM8 --label focused --duration 300
python ml/record_eeg.py --port COM8 --label relaxed --duration 300
python ml/record_eeg.py --port COM8 --label distracted --duration 300
python ml/record_eeg.py --port COM8 --label focuseddist --duration 300

# 2. Train (the label comes from the filename prefix)
python ml/eeg_focus_scorer.py recordings        # scikit-learn only
python ml/eeg_train_compare.py recordings       # adds TensorFlow + TFLite export

# 3. Score a new session
python ml/eeg_predict.py recordings/focused_20260321_120000.csv results.csv
python ml/eeg_dashboard.py recordings/focused_20260321_120000.csv
```

Close the Arduino Serial Monitor before recording; only one program can hold the port. TensorFlow is needed only for `eeg_train_compare.py`.

On Windows, run the training scripts with `python -X utf8 ...` (or set `PYTHONIOENCODING=utf-8`). They print arrow and box characters that the default Windows console encoding cannot show, and they stop with a `UnicodeEncodeError` otherwise.

Recordings and trained models are git-ignored. Phase 1 used 11 recordings (1,153 rows, 848 after cleaning). They were never committed to a repo and should still be on Mia's computer.

## Source

These are the final versions from phase 1 (Arduino and robot code March 23, training March 27, 2026). Dates in this README and in each file's header are Mia's local time (US Eastern); the history repo's commit times are UTC, so some of them fall a day later. The earlier EDF/MNE preprocessing path and the first two-class pipeline were dropped during phase 1 and are not included. The full development history, including earlier sketches, the data-collection and model-training scripts, and the chat transcripts, is in the separate `test-eeg` history repo.
