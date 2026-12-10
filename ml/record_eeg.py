# Created: 2026-03-20    Final version: 2026-03-20
# Dates are Mia's local time (US Eastern), from the phase 1 chat history.
# Default baud changed to 115200 on 2026-12-09.
"""
MindWave Edge Impulse CSV recorder
Reads from Arduino Nano 33 Serial port and saves to a timestamped CSV file

Usage:
    python record_eeg.py --port COM8 --label focused --duration 300

Requirements:
    pip install pyserial

Arguments:
    --port      Serial port (Windows: COM8, Mac/Linux: /dev/ttyACM0)
    --label     Session label (focused / relaxed / distracted)
    --duration  Recording duration in seconds (default: 300 = 5 minutes)
    --baud      Baud rate (default: 115200)
    --output    Output folder (default: ./recordings)
"""

import serial
import argparse
import os
import time
from datetime import datetime


HEADER = "timestamp_ms,delta,theta,lo-alpha,hi-alpha,lo-beta,hi-beta,lo-gamma,mid-gamma,attention,meditation,signal,blink"
NUM_COLUMNS = 13


def parse_args():
    parser = argparse.ArgumentParser(description="MindWave EEG CSV recorder")
    parser.add_argument("--port",     required=True,          help="Serial port e.g. COM8 or /dev/ttyACM0")
    parser.add_argument("--label",    required=True,          help="Session label e.g. focused, relaxed, distracted")
    parser.add_argument("--duration", type=int, default=300,  help="Recording duration in seconds (default 300)")
    parser.add_argument("--baud",     type=int, default=115200, help="Baud rate (default 115200, matches mindwave_spike_ei.ino)")
    parser.add_argument("--output",   default="recordings",   help="Output folder (default ./recordings)")
    return parser.parse_args()


def is_csv_line(line):
    """Return True if line looks like a valid 13-column CSV data line."""
    parts = line.strip().split(",")
    if len(parts) != NUM_COLUMNS:
        return False
    try:
        [float(p) for p in parts]
        return True
    except ValueError:
        return False


def main():
    args = parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Timestamped filename: recordings/focused_20250320_143022.csv
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = os.path.join(args.output, f"{args.label}_{timestamp}.csv")

    print(f"─────────────────────────────────────────")
    print(f"MindWave EEG recorder")
    print(f"Port:     {args.port}")
    print(f"Label:    {args.label}")
    print(f"Duration: {args.duration}s")
    print(f"Output:   {filename}")
    print(f"─────────────────────────────────────────")
    print("Connecting to Arduino...")

    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
        time.sleep(2)
        print("Connected — waiting for EEG stream...\n")
    except serial.SerialException as e:
        print(f"Error: could not open {args.port}: {e}")
        return

    # Send 'r' to reset Arduino timestamp to 0 at start of session
    ser.write(b'r')
    time.sleep(0.1)

    samples    = 0
    start_time = None

    with open(filename, "w", newline="") as f:
        # Write header row
        f.write(HEADER + "\n")

        try:
            while True:
                raw = ser.readline()
                if not raw:
                    continue

                try:
                    line = raw.decode("utf-8", errors="ignore").strip()
                except Exception:
                    continue

                # Print non-CSV Arduino messages
                if not is_csv_line(line):
                    if line:
                        print(f"[ARDUINO] {line}")
                    continue

                # Start timer on first valid sample
                if start_time is None:
                    start_time = time.time()
                    print(f"Stream active — recording '{args.label}' for {args.duration}s")
                    print(f"Press Ctrl+C to stop early\n")

                elapsed = time.time() - start_time
                if elapsed >= args.duration:
                    break

                f.write(line + "\n")
                f.flush()
                samples += 1

                # Progress every 10 samples
                if samples % 10 == 0:
                    remaining = args.duration - int(elapsed)
                    # Parse key values for display
                    parts = line.split(",")
                    ts_ms  = parts[0]
                    attn   = parts[9]
                    medit  = parts[10]
                    signal = parts[11]
                    blink  = parts[12]
                    print(f"  [{remaining:3d}s left] t={ts_ms}ms  signal={signal}  attn={attn}  medit={medit}  blink={blink}  samples={samples}")

        except KeyboardInterrupt:
            print("\nRecording stopped early by user")
        finally:
            ser.close()

    duration_actual = int(time.time() - start_time) if start_time else 0
    print(f"\n─────────────────────────────────────────")
    print(f"Recording complete")
    print(f"Samples logged : {samples}")
    print(f"Duration       : {duration_actual}s")
    print(f"Saved to       : {filename}")
    print(f"─────────────────────────────────────────")
    print(f"\nTo open in Excel: double-click {filename}")
    print(f"To upload to Edge Impulse: use columns 2-13 (skip timestamp_ms)")

    if samples == 0:
        print("\nWARNING: No samples recorded")
        print("  - Check headset contact (signal must be <= 10)")
        print("  - Check CSV mode is ON (send 'c' via Serial Monitor)")
        print("  - Check correct COM port")


if __name__ == "__main__":
    main()
