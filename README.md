# Mind-Driven Robot

A LEGO SPIKE Prime robot driven by brain signals. A NeuroSky MindWave Mobile 2 headset streams EEG to an Arduino Nano 33 BLE Sense Rev2. The Arduino broadcasts the attention level and eye blinks over BLE, and the SPIKE Prime hub (running Pybricks) turns them into motion:

- **Attention sets speed.** Above 30, speed rises linearly up to 400 mm/s at attention 100. At 30 or below, the robot stops.
- **A blink reverses direction.** The hub beeps and its light turns red (forward) or blue (reverse).

```
MindWave Mobile 2 ──Bluetooth Classic──▶ HC-05 ──UART 57600──▶ Nano 33 BLE Sense Rev2 ──BLE broadcast, ch 2──▶ SPIKE Prime (Pybricks)
```

## Files

| Path | Runs on | What it does |
|---|---|---|
| [`arduino/mindwave_spike_ei/mindwave_spike_ei.ino`](arduino/mindwave_spike_ei/mindwave_spike_ei.ino) | Nano 33 BLE Sense Rev2 | Parses ThinkGear packets from the HC-05, detects blinks from raw EEG, broadcasts attention + blink count to the hub, and prints 13-column CSV over USB |
| [`spike/spike_focus_driver.py`](spike/spike_focus_driver.py) | SPIKE Prime hub (Pybricks) | Focus Driver: reads the broadcast and drives a `DriveBase` |
| [`arduino/hc05_at_setup/hc05_at_setup.ino`](arduino/hc05_at_setup/hc05_at_setup.ino) | Nano 33 BLE Sense Rev2 | One-time helper to configure the HC-05 to auto-connect to the MindWave |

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

## Source

These are the final versions from phase 1 (March 24, 2026). The full development history, including earlier sketches, the data-collection and model-training scripts, and the chat transcripts, is in the separate `test-eeg` history repo.
