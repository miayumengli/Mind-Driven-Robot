#!/usr/bin/env python3
# Created: 2026-03-27    Final version: 2026-03-27
# Dates are Mia's local time (US Eastern), from the phase 1 chat history.
"""
eeg_train_compare.py
--------------------
Train and compare TWO approaches on the same EEG data:

  A) scikit-learn  — Gradient Boosting (current best for small datasets)
  B) TensorFlow    — Dense neural network (scales better with more data)

Prints a head-to-head comparison and saves both models.
Automatically recommends the better one for your current dataset size.

Usage:
    python3 eeg_train_compare.py                         # scans current folder
    python3 eeg_train_compare.py /path/to/csv/folder
    python3 eeg_train_compare.py file1.csv file2.csv ...
"""

import sys
import os
import glob
import warnings
import pickle
import numpy as np
import pandas as pd

# ── scikit-learn ──────────────────────────────
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.impute          import SimpleImputer
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.ensemble        import GradientBoostingClassifier
from sklearn.metrics         import classification_report, confusion_matrix

# ── TensorFlow ────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # silence TF startup noise
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

DATA_DIR     = "."
SKL_OUTPUT   = "eeg_focus_model.pkl"       # scikit-learn model
TF_OUTPUT    = "eeg_focus_model_tf"        # TensorFlow SavedModel folder
TF_LITE_OUT  = "eeg_focus_model.tflite"   # TFLite for Arduino

LABEL_MAP = {
    "focuseddist": (2, "focused_distracted"),
    "focused":     (3, "focused"),
    "distracted":  (1, "distracted"),
    "relaxed":     (0, "relaxed"),
}
SCORE_LABELS = {0: "relaxed", 1: "distracted",
                2: "focused_distracted", 3: "focused"}

BLINK_MAX  = 2
MAX_SIGNAL = 0
TEST_SIZE  = 0.2
CV_FOLDS   = 5
RANDOM_STATE = 42

# TF training config
TF_EPOCHS      = 150
TF_BATCH_SIZE  = 16
TF_PATIENCE    = 20       # early stopping patience

DROP_COLS = {"timestamp_ms","signal","blink","label","score",
             "source_file","attention","meditation"}

# ─────────────────────────────────────────────
#  SHARED: load, clean, engineer features
#  (identical to eeg_focus_scorer.py)
# ─────────────────────────────────────────────

def label_from_filename(fname):
    base = os.path.basename(fname).lower()
    for prefix, (score, label) in LABEL_MAP.items():
        if base.startswith(prefix):
            return score, label
    return None, None


def load_all_files(sources):
    if len(sources) == 1 and os.path.isdir(sources[0]):
        files = sorted(glob.glob(os.path.join(sources[0], "*.csv")))
    else:
        files = sources

    all_dfs = []
    per_class = {}
    for fpath in files:
        score, label = label_from_filename(fpath)
        if label is None:
            continue
        df = pd.read_csv(fpath)
        df["label"] = label
        df["score"] = score
        df["source_file"] = os.path.basename(fpath)
        all_dfs.append(df)
        per_class.setdefault(label, []).append((os.path.basename(fpath), len(df)))

    print(f"  {'Class':<22} {'Score'}  {'Files':>5}  {'Rows':>6}")
    print(f"  {'-'*46}")
    for label, flist in sorted(per_class.items()):
        score = next(s for p,(s,l) in LABEL_MAP.items() if l==label)
        rows  = sum(r for _,r in flist)
        print(f"  {label:<22}   {score}    {len(flist):>5}  {rows:>6}")
    return pd.concat(all_dfs, ignore_index=True)


def clean(df):
    if "signal" in df.columns: df = df[df["signal"] <= MAX_SIGNAL].copy()
    if "blink"  in df.columns: df = df[df["blink"]  <= BLINK_MAX].copy()
    return df.reset_index(drop=True)


def engineer_features(df):
    eps = 1e-10
    if "lo-alpha" in df.columns: df["alpha"] = df["lo-alpha"] + df["hi-alpha"]
    if "lo-beta"  in df.columns: df["beta"]  = df["lo-beta"]  + df["hi-beta"]
    if "lo-gamma" in df.columns: df["gamma"] = df["lo-gamma"] + df["mid-gamma"]
    bands = ["delta","theta","alpha","beta","gamma"]
    df["alpha_beta_ratio"]  = df["alpha"] / (df["beta"]  + eps)
    df["theta_beta_ratio"]  = df["theta"] / (df["beta"]  + eps)
    df["theta_alpha_ratio"] = df["theta"] / (df["alpha"] + eps)
    df["delta_beta_ratio"]  = df["delta"] / (df["beta"]  + eps)
    df["engagement_index"]  = df["beta"]  / (df["alpha"] + df["theta"] + eps)
    df["relaxation_index"]  = df["alpha"] / (df["beta"]  + df["theta"] + eps)
    total = sum(df[b] for b in bands) + eps
    for b in bands: df[f"rel_{b}"] = df[b] / total
    for c in ["delta","theta","alpha","beta","gamma","lo-alpha","hi-alpha",
              "lo-beta","hi-beta","lo-gamma","mid-gamma"]:
        if c in df.columns: df[f"log_{c}"] = np.log1p(df[c])
    for feat in ["engagement_index","alpha_beta_ratio",
                 "theta_beta_ratio","relaxation_index"]:
        df[f"{feat}_roll_mean"] = (df.groupby("source_file")[feat]
                                     .transform(lambda x: x.rolling(3,min_periods=1).mean()))
        df[f"{feat}_roll_std"]  = (df.groupby("source_file")[feat]
                                     .transform(lambda x: x.rolling(3,min_periods=1)
                                                            .std().fillna(0)))
    for col in ["attention","meditation"]:
        if col in df.columns:
            df[f"{col}_zscore"] = (df.groupby("source_file")[col]
                                     .transform(lambda x: (x-x.mean())/(x.std()+eps)))
    return df


def get_X_y(df):
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    X = df[feature_cols].replace([np.inf,-np.inf], np.nan).values.astype(np.float64)
    y = df["score"].values.astype(int)
    return X, y, feature_cols


# ═════════════════════════════════════════════
#  MODEL A — scikit-learn Gradient Boosting
# ═════════════════════════════════════════════

def train_sklearn(X_train, y_train, X_test, y_test, feature_cols):
    print(f"\n{'─'*56}")
    print(f"  MODEL A — scikit-learn Gradient Boosting")
    print(f"{'─'*56}")

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     GradientBoostingClassifier(
                        n_estimators=150,
                        random_state=RANDOM_STATE)),
    ])

    # Cross-validation
    cv   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                            random_state=RANDOM_STATE)
    accs = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"  CV accuracy : {accs.mean():.3f} ± {accs.std():.3f}")

    # Final fit
    pipe.fit(X_train, y_train)
    y_pred   = pipe.predict(X_test)
    test_acc = (y_pred == y_test).mean()
    print(f"  Test accuracy: {test_acc:.3f}  "
          f"({int(test_acc*len(y_test))}/{len(y_test)} correct)")

    # Feature importance
    clf = pipe.named_steps["clf"]
    imp = clf.feature_importances_
    top = np.argsort(imp)[::-1][:5]
    print(f"\n  Top 5 features:")
    for i, idx in enumerate(top, 1):
        print(f"    {i}. {feature_cols[idx]:<35} {imp[idx]:.4f}")

    return pipe, test_acc


# ═════════════════════════════════════════════
#  MODEL B — TensorFlow Dense Neural Network
# ═════════════════════════════════════════════

def build_nn(n_features: int, n_classes: int, n_samples: int) -> keras.Model:
    """
    Builds a dense neural network scaled to dataset size.

    Small dataset  (<500):  2 hidden layers, heavy dropout
    Medium dataset (<2000): 3 hidden layers, moderate dropout
    Large dataset  (2000+): 4 hidden layers, light dropout
    """
    if n_samples < 500:
        units   = [64, 32]
        dropout = 0.4
    elif n_samples < 2000:
        units   = [128, 64, 32]
        dropout = 0.3
    else:
        units   = [256, 128, 64, 32]
        dropout = 0.2

    print(f"\n  Architecture: input({n_features})", end="")
    for u in units:
        print(f" → Dense({u})", end="")
    print(f" → output({n_classes})")
    print(f"  Dropout rate : {dropout}")

    inputs = keras.Input(shape=(n_features,), name="eeg_features")
    x = inputs

    for i, u in enumerate(units):
        x = layers.Dense(
            u,
            kernel_regularizer=regularizers.l2(1e-4),
            name=f"dense_{i+1}"
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_{i+1}")(x)
        x = layers.Dropout(dropout, name=f"drop_{i+1}")(x)

    outputs = layers.Dense(n_classes, activation="softmax",
                           name="predictions")(x)

    model = keras.Model(inputs, outputs, name="EEGFocusNet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_tensorflow(X_train, y_train, X_test, y_test, n_samples):
    print(f"\n{'─'*56}")
    print(f"  MODEL B — TensorFlow Neural Network")
    print(f"{'─'*56}")

    n_features = X_train.shape[1]
    n_classes  = len(np.unique(y_train))

    # Scale features
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    imp    = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(imp.fit_transform(X_train))
    X_te   = scaler.transform(imp.transform(X_test))

    # Build model
    model = build_nn(n_features, n_classes, n_samples)
    model.summary(print_fn=lambda x: print(f"  {x}"))

    # Class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    cw     = compute_class_weight("balanced",
                                   classes=np.unique(y_train), y=y_train)
    cw_dict = dict(enumerate(cw))
    print(f"\n  Class weights: {cw_dict}")

    # Callbacks
    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=TF_PATIENCE,
            restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10,
            min_lr=1e-6, verbose=0),
    ]

    # Train
    print(f"\n  Training (max {TF_EPOCHS} epochs, "
          f"early stopping patience={TF_PATIENCE}) …")
    history = model.fit(
        X_tr, y_train,
        validation_split=0.15,
        epochs=TF_EPOCHS,
        batch_size=TF_BATCH_SIZE,
        class_weight=cw_dict,
        callbacks=cb_list,
        verbose=0,
    )

    stopped_at = len(history.history["loss"])
    best_val   = max(history.history["val_accuracy"])
    print(f"  Stopped at epoch : {stopped_at}")
    print(f"  Best val accuracy: {best_val:.3f}")

    # Evaluate
    _, test_acc = model.evaluate(X_te, y_test, verbose=0)
    y_pred      = np.argmax(model.predict(X_te, verbose=0), axis=1)
    print(f"  Test accuracy    : {test_acc:.3f}  "
          f"({int(test_acc*len(y_test))}/{len(y_test)} correct)")

    # Training curve summary
    print(f"\n  Training curve (every 10 epochs):")
    print(f"  {'Epoch':>7}  {'Train acc':>10}  {'Val acc':>10}")
    hist_acc  = history.history["accuracy"]
    hist_vacc = history.history["val_accuracy"]
    for ep in range(0, stopped_at, max(1, stopped_at//10)):
        print(f"  {ep+1:>7}  {hist_acc[ep]:>10.3f}  {hist_vacc[ep]:>10.3f}")

    return model, scaler, imp, test_acc, y_pred


# ═════════════════════════════════════════════
#  SAVE MODELS
# ═════════════════════════════════════════════

def save_sklearn(pipe, feature_cols, path):
    bundle = {
        "pipeline":     pipe,
        "feature_cols": feature_cols,
        "score_labels": SCORE_LABELS,
        "label_map":    LABEL_MAP,
    }
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  → scikit-learn model : {path}  "
          f"({os.path.getsize(path)/1024:.0f} KB)")


def save_tensorflow(model, scaler, imputer, feature_cols, tf_path, tflite_path):
    # Native Keras format
    keras_path = tf_path + ".keras"
    model.save(keras_path)
    print(f"  → Keras model        : {keras_path}")

    # TFLite via export (TF 2.21 compatible)
    export_dir = tf_path + "_export"
    model.export(export_dir)
    converter = tf.lite.TFLiteConverter.from_saved_model(export_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    size_kb = os.path.getsize(tflite_path) / 1024
    print(f"  → TFLite model       : {tflite_path}  ({size_kb:.0f} KB)")

    # Save scaler params alongside
    scaler_path = tflite_path.replace(".tflite", "_scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump({"scaler": scaler, "imputer": imputer,
                     "feature_cols": feature_cols,
                     "score_labels": SCORE_LABELS}, f)
    print(f"  → TFLite scaler      : {scaler_path}")


# ═════════════════════════════════════════════
#  HEAD-TO-HEAD COMPARISON
# ═════════════════════════════════════════════

def print_comparison(skl_acc, tf_acc, n_samples,
                     y_test, skl_pred, tf_pred):
    print(f"\n{'='*56}")
    print(f"  HEAD-TO-HEAD COMPARISON")
    print(f"{'='*56}")
    print(f"\n  Dataset size : {n_samples} samples")
    print(f"\n  {'Model':<30} {'Test Acc':>10}  {'Winner'}")
    print(f"  {'-'*50}")
    skl_w = "  ★" if skl_acc >= tf_acc else ""
    tf_w  = "  ★" if tf_acc  >  skl_acc else ""
    print(f"  {'scikit-learn (Gradient Boost)':<30} {skl_acc:>10.3f}{skl_w}")
    print(f"  {'TensorFlow (Neural Network)':<30} {tf_acc:>10.3f}{tf_w}")

    diff = abs(skl_acc - tf_acc)

    print(f"\n  Recommendation:")
    if n_samples < 500:
        print(f"  → Use scikit-learn. With only {n_samples} samples,")
        print(f"    the neural network does not have enough data to")
        print(f"    learn reliably. Collect 500+ samples to see TF improve.")
    elif n_samples < 2000:
        if skl_acc >= tf_acc:
            print(f"  → scikit-learn still leads by {diff:.3f}.")
            print(f"    Keep collecting data — TF typically overtakes")
            print(f"    sklearn around 2,000–5,000 samples.")
        else:
            print(f"  → TensorFlow is pulling ahead by {diff:.3f}.")
            print(f"    Your dataset is growing into the neural network's")
            print(f"    sweet spot. Keep collecting more data.")
    else:
        if tf_acc >= skl_acc:
            print(f"  → Use TensorFlow. With {n_samples} samples the neural")
            print(f"    network is now the stronger choice.")
        else:
            print(f"  → scikit-learn still competitive. Consider a deeper")
            print(f"    network or more data augmentation.")

    # Per-class breakdown
    print(f"\n  Per-class accuracy comparison:")
    target_names = [SCORE_LABELS[i] for i in range(4)]
    classes = sorted(set(y_test))
    print(f"  {'Class':<22} {'sklearn':>8}  {'TF':>8}")
    print(f"  {'-'*42}")
    for c in classes:
        mask    = y_test == c
        skl_c   = (skl_pred[mask] == c).mean() if mask.any() else 0
        tf_c    = (tf_pred[mask]  == c).mean() if mask.any() else 0
        winner  = "← skl" if skl_c > tf_c else ("← tf" if tf_c > skl_c else "tie")
        print(f"  {SCORE_LABELS[c]:<22} {skl_c:>8.3f}  {tf_c:>8.3f}  {winner}")

    print(f"\n  Saved models:")
    print(f"  eeg_focus_model.pkl        ← use with eeg_predict.py")
    print(f"  eeg_focus_model_tf/        ← TensorFlow SavedModel")
    print(f"  eeg_focus_model.tflite     ← Arduino / mobile")
    print(f"{'='*56}\n")


# ═════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════

def main(sources):
    print(f"\n{'='*56}")
    print(f"  EEG Focus — sklearn vs TensorFlow Comparison")
    print(f"{'='*56}\n")

    # ── Load & prepare ───────────────────────
    print("[1/4] Loading files …")
    df = load_all_files(sources)

    print(f"\n[2/4] Cleaning & engineering features …")
    df = clean(df)
    df = engineer_features(df)

    X, y, feature_cols = get_X_y(df)
    n_samples = len(X)
    print(f"  → {n_samples} samples, {len(feature_cols)} features, "
          f"{len(np.unique(y))} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # ── Train both models ────────────────────
    print(f"\n[3/4] Training models …")
    skl_pipe, skl_acc         = train_sklearn(X_train, y_train,
                                               X_test,  y_test, feature_cols)
    tf_model, tf_scaler, tf_imp, tf_acc, tf_pred = \
        train_tensorflow(X_train, y_train, X_test, y_test, n_samples)

    skl_pred = skl_pipe.predict(X_test)

    # ── Save ────────────────────────────────
    print(f"\n[4/4] Saving models …")
    save_sklearn(skl_pipe, feature_cols, SKL_OUTPUT)
    save_tensorflow(tf_model, tf_scaler, tf_imp,
                    feature_cols, TF_OUTPUT, TF_LITE_OUT)

    # ── Compare ─────────────────────────────
    print_comparison(skl_acc, tf_acc, n_samples,
                     y_test, skl_pred, tf_pred)


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    sources = sys.argv[1:] if len(sys.argv) > 1 else [DATA_DIR]
    main(sources)
