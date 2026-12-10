#!/usr/bin/env python3
# Created: 2026-03-22    Final version: 2026-03-22
# Dates are Mia's local time (US Eastern), from the phase 1 chat history.
"""
eeg_predict.py
--------------
Load a trained focus model and score new EEG recordings.

Outputs a focus score 0–3 for every row:
    0 = relaxed
    1 = distracted
    2 = focused with distraction
    3 = fully focused

Two modes:
  BATCH   — score a whole CSV file, save results to output CSV
  LIVE    — simulate real-time scoring row-by-row (or use with
            a script that streams live data)

Usage:
    python3 eeg_predict.py new_recording.csv                  # batch
    python3 eeg_predict.py new_recording.csv results.csv      # batch + save
    python3 eeg_predict.py --live new_recording.csv           # live simulation
    python3 eeg_predict.py --live new_recording.csv --delay 1 # 1 sec between rows
"""

import sys
import os
import time
import argparse
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

MODEL_PATH   = "eeg_focus_model.pkl"   # path to saved .pkl model
BLINK_MAX    = 2                        # drop rows with blink > this
MAX_SIGNAL   = 0                        # drop rows with signal > this

# Score display settings
SCORE_LABELS = {
    0: "relaxed",
    1: "distracted",
    2: "focused+distracted",
    3: "focused",
}

SCORE_BARS = {
    0: "░░░░░░░░░░",
    1: "███░░░░░░░",
    2: "██████░░░░",
    3: "██████████",
}

SCORE_COLORS = {   # ANSI terminal colors
    0: "\033[94m",   # blue
    1: "\033[91m",   # red
    2: "\033[93m",   # yellow
    3: "\033[92m",   # green
}
RESET = "\033[0m"

# ─────────────────────────────────────────────


# ══════════════════════════════════════════════
#  FEATURE ENGINEERING  (must match training)
# ══════════════════════════════════════════════

DROP_COLS = {"timestamp_ms", "signal", "blink", "label", "score",
             "source_file", "attention", "meditation"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering used during training."""
    eps = 1e-10

    # Combine sub-bands
    if "lo-alpha" in df.columns:
        df["alpha"] = df["lo-alpha"] + df["hi-alpha"]
    if "lo-beta" in df.columns:
        df["beta"]  = df["lo-beta"]  + df["hi-beta"]
    if "lo-gamma" in df.columns:
        df["gamma"] = df["lo-gamma"] + df["mid-gamma"]

    bands = ["delta", "theta", "alpha", "beta", "gamma"]

    # Focus ratios
    df["alpha_beta_ratio"]  = df["alpha"] / (df["beta"]  + eps)
    df["theta_beta_ratio"]  = df["theta"] / (df["beta"]  + eps)
    df["theta_alpha_ratio"] = df["theta"] / (df["alpha"] + eps)
    df["delta_beta_ratio"]  = df["delta"] / (df["beta"]  + eps)
    df["engagement_index"]  = df["beta"]  / (df["alpha"] + df["theta"] + eps)
    df["relaxation_index"]  = df["alpha"] / (df["beta"]  + df["theta"] + eps)

    # Relative band powers
    total = sum(df[b] for b in bands) + eps
    for b in bands:
        df[f"rel_{b}"] = df[b] / total

    # Log transform
    log_cols = ["delta", "theta", "alpha", "beta", "gamma",
                "lo-alpha", "hi-alpha", "lo-beta", "hi-beta",
                "lo-gamma", "mid-gamma"]
    for c in log_cols:
        if c in df.columns:
            df[f"log_{c}"] = np.log1p(df[c])

    # Rolling statistics (3-sample window)
    for feat in ["engagement_index", "alpha_beta_ratio",
                 "theta_beta_ratio", "relaxation_index"]:
        df[f"{feat}_roll_mean"] = df[feat].rolling(3, min_periods=1).mean()
        df[f"{feat}_roll_std"]  = df[feat].rolling(3, min_periods=1).std().fillna(0)

    # Attention / meditation z-score
    for col in ["attention", "meditation"]:
        if col in df.columns:
            mu  = df[col].mean()
            std = df[col].std() + eps
            df[f"{col}_zscore"] = (df[col] - mu) / std

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove noisy / blink rows."""
    if "signal" in df.columns:
        df = df[df["signal"] <= MAX_SIGNAL].copy()
    if "blink" in df.columns:
        df = df[df["blink"] <= BLINK_MAX].copy()
    return df.reset_index(drop=True)


# ══════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════

def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Run eeg_focus_scorer.py first to train and save the model."
        )
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    print(f"  ✓ Model loaded: {model_path}")
    return bundle["pipeline"], bundle["feature_cols"]


def prepare_X(df: pd.DataFrame, feature_cols: list) -> np.ndarray:
    """Align dataframe columns to what the model expects."""
    # Add any missing columns as 0
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    X = (df[feature_cols]
         .replace([np.inf, -np.inf], np.nan)
         .values.astype(np.float64))
    return X


# ══════════════════════════════════════════════
#  BATCH MODE
# ══════════════════════════════════════════════

def predict_batch(csv_path: str, output_path: str, model_path: str):
    print(f"\n{'='*60}")
    print(f"  EEG Focus Scorer — Batch Prediction")
    print(f"{'='*60}\n")

    pipeline, feature_cols = load_model(model_path)

    # Load and process
    df_raw = pd.read_csv(csv_path)
    print(f"  Input  : {csv_path}  ({len(df_raw)} rows)")

    df = clean(df_raw.copy())
    print(f"  Clean  : {len(df)} rows after blink/noise filter")

    df = engineer_features(df)
    X  = prepare_X(df, feature_cols)

    # Predict
    scores = pipeline.predict(X)
    probs  = pipeline.predict_proba(X)   # shape: (n, 4)

    df["focus_score"] = scores
    df["focus_label"] = [SCORE_LABELS[s] for s in scores]
    for i, lbl in SCORE_LABELS.items():
        df[f"prob_{lbl}"] = probs[:, i]

    # ── Summary ─────────────────────────────────
    print(f"\n  ── Score Distribution ──────────────────────")
    counts = pd.Series(scores).value_counts().sort_index()
    for score, count in counts.items():
        label = SCORE_LABELS[score]
        pct   = count / len(scores) * 100
        bar   = "█" * int(pct / 5)
        print(f"  [{score}] {label:<22} {count:>4} rows  "
              f"({pct:5.1f}%)  {bar}")

    mean_score = scores.mean()
    print(f"\n  Mean focus score : {mean_score:.2f} / 3.0")
    print(f"  Interpretation   : ", end="")
    if mean_score >= 2.5:
        print("Strong focus 🎯")
    elif mean_score >= 1.8:
        print("Moderate focus with some distraction")
    elif mean_score >= 1.0:
        print("Mostly distracted")
    else:
        print("Relaxed / low engagement")

    # ── Save ────────────────────────────────────
    # Merge predictions back to original rows by index
    df_out = df_raw.copy()
    df_out["focus_score"] = np.nan
    df_out["focus_label"] = ""
    df_out.loc[df.index, "focus_score"] = scores
    df_out.loc[df.index, "focus_label"] = df["focus_label"].values

    df_out.to_csv(output_path, index=False)
    print(f"\n  Results saved to : {output_path}")
    print(f"  Columns added    : focus_score, focus_label")
    print(f"{'='*60}\n")

    return df


# ══════════════════════════════════════════════
#  LIVE / STREAMING MODE
# ══════════════════════════════════════════════

def predict_live(csv_path: str, model_path: str, delay: float = 1.0):
    """
    Simulates real-time prediction by processing one row at a time.
    In a real deployment, replace the CSV read with a live data stream
    from your headset SDK.
    """
    print(f"\n{'='*60}")
    print(f"  EEG Focus Scorer — Live Simulation")
    print(f"  (Press Ctrl+C to stop)")
    print(f"{'='*60}\n")

    pipeline, feature_cols = load_model(model_path)

    df_raw = pd.read_csv(csv_path)
    df     = clean(df_raw.copy())
    df     = engineer_features(df)
    X      = prepare_X(df, feature_cols)

    print(f"  {'Time':>8}   {'Score'}  {'Label':<22}  {'Confidence':>12}  {'Bar'}")
    print(f"  {'-'*70}")

    score_history = []

    for i in range(len(X)):
        row_X  = X[i:i+1]
        score  = int(pipeline.predict(row_X)[0])
        prob   = pipeline.predict_proba(row_X)[0]
        conf   = prob[score] * 100

        label  = SCORE_LABELS[score]
        bar    = SCORE_BARS[score]
        color  = SCORE_COLORS[score]

        # Timestamp from data if available
        if "timestamp_ms" in df.columns:
            ts = f"{df['timestamp_ms'].iloc[i]/1000:.1f}s"
        else:
            ts = f"{i}s"

        print(f"  {ts:>8}   [{score}]  "
              f"{color}{label:<22}{RESET}  "
              f"{conf:>10.1f}%  {color}{bar}{RESET}")

        score_history.append(score)

        # Rolling average every 10 rows
        if len(score_history) % 10 == 0:
            avg = np.mean(score_history[-10:])
            print(f"\n  ── 10-row rolling average: {avg:.2f}/3.0 "
                  f"({'focused' if avg >= 2 else 'not focused'}) ──\n")

        time.sleep(delay)

    # Final summary
    arr = np.array(score_history)
    print(f"\n{'='*60}")
    print(f"  Session Summary")
    print(f"{'='*60}")
    for s, lbl in SCORE_LABELS.items():
        pct = (arr == s).mean() * 100
        bar = "█" * int(pct / 5)
        print(f"  [{s}] {lbl:<22}  {pct:5.1f}%  {bar}")
    print(f"\n  Mean focus score : {arr.mean():.2f} / 3.0")
    print(f"{'='*60}\n")


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Score EEG focus state from CSV using trained model"
    )
    parser.add_argument("input_csv",
        help="Path to input CSV file")
    parser.add_argument("output_csv", nargs="?",
        help="Path to save results (batch mode only)")
    parser.add_argument("--model", default=MODEL_PATH,
        help=f"Path to model .pkl file (default: {MODEL_PATH})")
    parser.add_argument("--live", action="store_true",
        help="Run in live simulation mode (row by row)")
    parser.add_argument("--delay", type=float, default=1.0,
        help="Seconds between rows in live mode (default: 1.0)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.live:
        predict_live(args.input_csv, args.model, args.delay)
    else:
        out = args.output_csv or args.input_csv.replace(".csv", "_scored.csv")
        predict_batch(args.input_csv, out, args.model)
