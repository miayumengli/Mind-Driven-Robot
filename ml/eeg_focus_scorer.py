#!/usr/bin/env python3
# Created: 2026-03-22    Final version: 2026-03-22
# Dates are Mia's local time (US Eastern), from the phase 1 chat history.
"""
eeg_focus_scorer.py
-------------------
Train a 4-class EEG focus classifier from multiple CSV files.
Outputs a score 0–3 representing mental state:

    0 = relaxed
    1 = distracted
    2 = focused with distraction
    3 = fully focused

The script auto-detects the class label from the filename prefix,
so you can add more recordings just by dropping files in the folder.

Usage:
    python3 eeg_focus_scorer.py                          # uses DATA_DIR below
    python3 eeg_focus_scorer.py /path/to/csv/folder      # custom folder
    python3 eeg_focus_scorer.py file1.csv file2.csv ...  # explicit files
"""

import sys
import os
import glob
import warnings
import numpy as np
import pandas as pd
import pickle

from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.impute          import SimpleImputer
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split, GridSearchCV)
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm             import SVC
from sklearn.linear_model    import LogisticRegression
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.metrics         import (classification_report, confusion_matrix,
                                     roc_auc_score)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

# Folder containing your CSV files (used when no arguments given)
DATA_DIR = "."

# Where to save the trained model
MODEL_OUTPUT = "eeg_focus_model.pkl"

# Filename prefix → (score, display label)
# Files whose names START WITH the key get that label.
# Edit or extend this dict to add new states.
LABEL_MAP = {
    "focuseddist": (2, "focused_distracted"),   # must come before "focused"
    "focused":     (3, "focused"),
    "distracted":  (1, "distracted"),
    "relaxed":     (0, "relaxed"),
}

# Score → human label (for display in predictions)
SCORE_LABELS = {
    0: "relaxed",
    1: "distracted",
    2: "focused_distracted",
    3: "focused",
}

# Signal cleaning
BLINK_MAX          = 2      # drop rows with blink intensity > this
MAX_SIGNAL_QUALITY = 0      # 0 = perfect (NeuroSky); raise to keep noisier rows

# Training
TEST_SIZE      = 0.2
CV_FOLDS       = 5
RANDOM_STATE   = 42
TOP_N_FEATURES = 15

# ─────────────────────────────────────────────


# ══════════════════════════════════════════════
#  STEP 1 — DISCOVER & LOAD FILES
# ══════════════════════════════════════════════

def label_from_filename(fname: str):
    """Return (score, label_str) by matching filename prefix to LABEL_MAP."""
    base = os.path.basename(fname).lower()
    for prefix, (score, label) in LABEL_MAP.items():
        if base.startswith(prefix):
            return score, label
    return None, None


def load_all_files(sources) -> pd.DataFrame:
    """
    sources: list of file paths, OR a single directory path.
    Returns combined DataFrame with 'label' and 'score' columns added.
    """
    print(f"\n{'='*64}")
    print(f"  EEG Focus Scorer — 4-Class Training Pipeline")
    print(f"{'='*64}")
    print(f"\n[1/5] Loading files …")

    # Resolve file list
    if len(sources) == 1 and os.path.isdir(sources[0]):
        files = sorted(glob.glob(os.path.join(sources[0], "*.csv")))
    else:
        files = sources

    if not files:
        raise FileNotFoundError(f"No CSV files found in: {sources}")

    all_dfs   = []
    skipped   = []
    per_class = {}

    for fpath in files:
        score, label = label_from_filename(fpath)
        if label is None:
            skipped.append(fpath)
            continue

        df = pd.read_csv(fpath)
        df["label"] = label
        df["score"] = score
        df["source_file"] = os.path.basename(fpath)
        all_dfs.append(df)

        per_class.setdefault(label, []).append((os.path.basename(fpath), len(df)))

    if skipped:
        print(f"  ⚠ Skipped (no matching prefix): {[os.path.basename(f) for f in skipped]}")

    print(f"\n  {'Class':<22} {'Score'}  {'Files':>5}  {'Rows':>6}")
    print(f"  {'-'*48}")
    total_rows = 0
    for label, file_list in sorted(per_class.items(), key=lambda x: x[1][0]):
        score = next(s for p, (s, l) in LABEL_MAP.items() if l == label)
        rows  = sum(r for _, r in file_list)
        total_rows += rows
        print(f"  {label:<22}   {score}    {len(file_list):>5}  {rows:>6}")
        for fname, nrows in file_list:
            print(f"    {'':20} ↳ {fname}  ({nrows} rows)")
    print(f"  {'TOTAL':<22}         {len(all_dfs):>5}  {total_rows:>6}")

    combined = pd.concat(all_dfs, ignore_index=True)
    return combined


# ══════════════════════════════════════════════
#  STEP 2 — CLEAN
# ══════════════════════════════════════════════

def clean(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[2/5] Cleaning …")
    before = len(df)

    if "signal" in df.columns:
        df = df[df["signal"] <= MAX_SIGNAL_QUALITY].copy()

    if "blink" in df.columns:
        df = df[df["blink"] <= BLINK_MAX].copy()

    dropped = before - len(df)
    print(f"  → Dropped {dropped} noisy/blink rows  "
          f"({dropped/before*100:.1f}%)")
    print(f"  → Remaining: {len(df)} rows")

    # Show per-class counts after cleaning
    print(f"\n  Clean rows per class:")
    for label, grp in df.groupby("label"):
        score = grp["score"].iloc[0]
        print(f"    [{score}] {label:<22}  {len(grp):>5} rows")

    return df.reset_index(drop=True)


# ══════════════════════════════════════════════
#  STEP 3 — FEATURE ENGINEERING
# ══════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[3/5] Engineering features …")
    eps = 1e-10

    # Combine sub-bands
    if "lo-alpha" in df.columns:  df["alpha"] = df["lo-alpha"] + df["hi-alpha"]
    if "lo-beta"  in df.columns:  df["beta"]  = df["lo-beta"]  + df["hi-beta"]
    if "lo-gamma" in df.columns:  df["gamma"] = df["lo-gamma"] + df["mid-gamma"]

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

    # Log transform (stabilise large values)
    log_cols = ["delta","theta","alpha","beta","gamma",
                "lo-alpha","hi-alpha","lo-beta","hi-beta","lo-gamma","mid-gamma"]
    for c in log_cols:
        if c in df.columns:
            df[f"log_{c}"] = np.log1p(df[c])

    # Rolling statistics per source file (3-sample window ≈ 3 sec)
    for feat in ["engagement_index", "alpha_beta_ratio",
                 "theta_beta_ratio", "relaxation_index"]:
        df[f"{feat}_roll_mean"] = (df.groupby("source_file")[feat]
                                     .transform(lambda x: x.rolling(3, min_periods=1).mean()))
        df[f"{feat}_roll_std"]  = (df.groupby("source_file")[feat]
                                     .transform(lambda x: x.rolling(3, min_periods=1)
                                                            .std().fillna(0)))

    # Attention / meditation z-score per session
    for col in ["attention", "meditation"]:
        if col in df.columns:
            df[f"{col}_zscore"] = (df.groupby("source_file")[col]
                                     .transform(lambda x: (x - x.mean()) / (x.std() + eps)))

    n_features = len([c for c in df.columns
                      if c not in ["label","score","source_file",
                                   "timestamp_ms","signal","blink"]])
    print(f"  → {n_features} features engineered")
    return df


# ══════════════════════════════════════════════
#  STEP 4 — TRAIN & EVALUATE
# ══════════════════════════════════════════════

DROP_COLS = {"timestamp_ms","signal","blink","label","score",
             "source_file","attention","meditation"}

def get_X_y(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    X = (df[feature_cols]
         .replace([np.inf, -np.inf], np.nan)
         .values.astype(np.float64))
    y = df["score"].values.astype(int)
    return X, y, feature_cols


def build_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])


def compare_models(X_train, y_train):
    print(f"\n  Comparing models ({CV_FOLDS}-fold stratified CV) …")
    print(f"  {'Model':<28} {'Accuracy':>10}  {'±':>5}")
    print(f"  {'-'*48}")

    candidates = {
        "Random Forest":       RandomForestClassifier(n_estimators=300,
                                   random_state=RANDOM_STATE),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150,
                                   random_state=RANDOM_STATE),
        "SVM (RBF)":           SVC(kernel="rbf", probability=True,
                                   random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=1000,
                                   random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
    }

    cv      = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    results = {}

    for name, clf in candidates.items():
        pipe = build_pipeline(clf)
        acc  = cross_val_score(pipe, X_train, y_train,
                               cv=cv, scoring="accuracy")
        results[name] = {"pipeline": pipe,
                         "acc": acc.mean(), "acc_std": acc.std()}
        print(f"  {name:<28} {acc.mean():>10.3f}  {acc.std():>5.3f}")

    best = max(results, key=lambda k: results[k]["acc"])
    print(f"\n  ★ Best: {best}  (Accuracy = {results[best]['acc']:.3f})")
    return results, best


def train(csv_sources, model_path: str):
    # 1. Load
    df = load_all_files(csv_sources)

    # 2. Clean
    df = clean(df)

    # 3. Features
    df = engineer_features(df)

    print(f"\n[4/5] Training classifier …")
    X, y, feature_cols = get_X_y(df)
    print(f"  → Total samples : {len(X)}")
    print(f"  → Features      : {len(feature_cols)}")
    print(f"  → Classes       : {sorted(set(y))}  "
          f"({[SCORE_LABELS[s] for s in sorted(set(y))]})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    results, best_name = compare_models(X_train, y_train)

    # Tune best model if it's Random Forest
    best_pipe = results[best_name]["pipeline"]
    if "Random Forest" in best_name:
        print(f"\n  Tuning Random Forest …")
        param_grid = {
            "clf__n_estimators": [200, 300, 500],
            "clf__max_depth":    [None, 15, 30],
            "clf__min_samples_split": [2, 5],
        }
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                              random_state=RANDOM_STATE)
        gs = GridSearchCV(build_pipeline(
                RandomForestClassifier(random_state=RANDOM_STATE)),
                param_grid, cv=cv, scoring="accuracy",
                n_jobs=-1, verbose=0)
        gs.fit(X_train, y_train)
        best_pipe = gs.best_estimator_
        print(f"  → Best params: {gs.best_params_}")
    else:
        best_pipe.fit(X_train, y_train)

    # ── Evaluate ────────────────────────────────
    y_pred  = best_pipe.predict(X_test)
    target_names = [SCORE_LABELS[s] for s in sorted(set(y))]

    print(f"\n  ── Test Set Results ─────────────────────────────")
    report = classification_report(y_test, y_pred,
                                   target_names=target_names)
    for line in report.strip().split("\n"):
        print(f"  {line}")

    # Confusion matrix
    classes = sorted(set(y))
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    col_w = 20
    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
    print(f"  {'':>{col_w}}", end="")
    for s in classes:
        print(f"  {SCORE_LABELS[s]:>{col_w}}", end="")
    print()
    for i, s in enumerate(classes):
        print(f"  {SCORE_LABELS[s]:>{col_w}}", end="")
        for val in cm[i]:
            print(f"  {val:>{col_w}}", end="")
        print()

    # Feature importance
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp     = clf.feature_importances_
        indices = np.argsort(imp)[::-1][:TOP_N_FEATURES]
        print(f"\n  Top {TOP_N_FEATURES} Most Important Features:")
        print(f"  {'Rank':<6} {'Feature':<38} {'Importance':>10}")
        print(f"  {'-'*56}")
        for rank, idx in enumerate(indices, 1):
            print(f"  {rank:<6} {feature_cols[idx]:<38} {imp[idx]:>10.4f}")

    # 5. Save
    print(f"\n[5/5] Saving model …")
    bundle = {
        "pipeline":     best_pipe,
        "feature_cols": feature_cols,
        "score_labels": SCORE_LABELS,
        "label_map":    LABEL_MAP,
    }
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    size_kb = os.path.getsize(model_path) / 1024
    print(f"  → Saved: {model_path}  ({size_kb:.1f} KB)")

    acc_test = (y_pred == y_test).mean()
    print(f"\n{'='*64}")
    print(f"  ✓ Training complete!")
    print(f"  Best model  : {best_name}")
    print(f"  Test accuracy: {acc_test:.3f}  ({int(acc_test*len(y_test))}/{len(y_test)} correct)")
    print(f"  Model saved : {model_path}")
    print(f"{'='*64}")

    print(f"""
  ── How to predict on a new recording ──────────────────
  import pickle, pandas as pd
  from eeg_focus_scorer import engineer_features, DROP_COLS, SCORE_LABELS

  bundle   = pickle.load(open('{model_path}', 'rb'))
  pipeline = bundle['pipeline']
  cols     = bundle['feature_cols']

  df       = pd.read_csv('new_recording.csv')
  df       = engineer_features(df)          # same feature engineering
  X_new    = df[cols].replace([float('inf'), float('-inf')], float('nan')).values
  scores   = pipeline.predict(X_new)        # array of 0/1/2/3 per row
  labels   = [SCORE_LABELS[s] for s in scores]
  df['focus_score'] = scores
  df['focus_label'] = labels
  print(df[['focus_score','focus_label']].value_counts())
""")

    return best_pipe


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        sources = sys.argv[1:]   # file paths or a single directory
    else:
        sources = [DATA_DIR]     # default: scan current directory

    train(sources, MODEL_OUTPUT)
