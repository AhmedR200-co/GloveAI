"""
glove.py - Smart glove gesture model (5 flex sensors -> label)

Rewritten from "model 1.py" (Telegram Desktop). The original logic is kept
(shape of the dataset, the 4 operations, RandomForest) but the bugs that made
it unusable are fixed:

  1. Appending with encoding='utf-8-sig' injected a BOM before EVERY new row,
     corrupting the CSV after the second sample. -> BOM is written once.
  2. Bare `except: pass` swallowed every error, so typos looked like silence.
     -> explicit messages and exit codes.
  3. 'AHMED' and 'ahmed' were two different classes with contradictory
     readings, which makes the model unable to learn either. -> labels are
     normalised and contradictions are reported, not hidden.
  4. model.predict([5 floats]) raises a sklearn warning (1-D input). -> 2-D.
  5. No way to know whether the dataset is big enough. -> `audit` + real
     cross-validation numbers instead of a silent "OK".

Commands
    python glove.py audit
    python glove.py collect
    python glove.py train
    python glove.py predict  100 500 0 1023 850
    python glove.py live [--simulate | --port COM5]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "datasets", "glove_sensors_dataset.csv")
MODEL_FILE = os.path.join(HERE, "glove_model_ai.pkl")
META_FILE = os.path.join(HERE, "glove_model_meta.json")

SENSORS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
ADC_MIN, ADC_MAX = 0, 1023          # Arduino analogRead range
MIN_PER_CLASS = 10                  # below this the model is a demo, not a model


# ── dataset ──────────────────────────────────────────────────────────────────
def normalise(label: str) -> str:
    """One gesture = one class, regardless of how it was typed."""
    return " ".join(str(label).split()).upper()


def load_dataset(path: str = DATA_FILE) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=SENSORS + ["label"])
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in SENSORS + ["label"] if c not in df.columns]
    if missing:
        raise SystemExit(f"[!] {os.path.basename(path)} is missing columns: {missing}")
    df["label"] = df["label"].map(normalise)
    return df


def validate_reading(values) -> list[float]:
    if len(values) != 5:
        raise ValueError(f"expected 5 sensor values, got {len(values)}")
    try:
        nums = [float(v) for v in values]
    except ValueError:
        raise ValueError(f"non-numeric sensor value in {values}")
    for name, v in zip(SENSORS, nums):
        if not (ADC_MIN <= v <= ADC_MAX):
            raise ValueError(f"{name}={v} is outside {ADC_MIN}..{ADC_MAX}")
    return nums


def append_sample(values: list[float], label: str, path: str = DATA_FILE) -> None:
    """Append one row. The BOM is written only when the file is created."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    is_new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, mode="a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(SENSORS + ["label"])
        writer.writerow(list(values) + [normalise(label)])


# ── audit ────────────────────────────────────────────────────────────────────
def cmd_audit(args) -> int:
    df = load_dataset()
    print(f"\n=== Dataset audit: {DATA_FILE} ===")
    print(f"rows            : {len(df)}")
    if df.empty:
        print("[!] empty dataset - run:  python glove.py collect")
        return 1

    counts = df["label"].value_counts()
    print(f"classes         : {len(counts)}")
    print(f"raw labels seen : {sorted(set(counts.index))}")
    print(f"\n{'CLASS':<14}{'SAMPLES':>8}   {'STATUS'}")
    for label, n in counts.items():
        status = "ok" if n >= MIN_PER_CLASS else "TOO FEW"
        print(f"{label:<14}{n:>8}   {status}")

    bad = []
    for col in SENSORS:
        v = pd.to_numeric(df[col], errors="coerce")
        if v.isna().any():
            bad.append(f"{col}: {int(v.isna().sum())} non-numeric")
        out = int(((v < ADC_MIN) | (v > ADC_MAX)).sum())
        if out:
            bad.append(f"{col}: {out} outside {ADC_MIN}..{ADC_MAX}")
    print(f"\nvalue problems  : {'; '.join(bad) if bad else 'none'}")

    # identical feature vectors that claim different gestures
    dup = df[df.duplicated(SENSORS, keep=False)].sort_values(SENSORS)
    if not dup.empty:
        print(f"\n[!] {len(dup)} rows share an identical sensor reading but disagree:")
        for _, r in dup.iterrows():
            print("    ", " ".join(f"{r[c]:>7}" for c in SENSORS), "->", r["label"])

    print(f"\nminimum usable  : {MIN_PER_CLASS} samples x {len(counts)} classes "
          f"= {MIN_PER_CLASS * len(counts)} rows (you have {len(df)})\n")
    return 0


# ── collect ──────────────────────────────────────────────────────────────────
def cmd_collect(args) -> int:
    """Guided recording. This is what actually fixes the project - real data."""
    print("\n=== Collect glove samples ===")
    print(f"Enter the 5 sensor values as: Thumb Index Middle Ring Pinky")
    print(f"(0..{ADC_MAX}). Empty label stops.\n")
    saved = 0
    while True:
        try:
            label = input("label (e.g. FIST): ").strip()
        except EOFError:
            break
        if not label:
            break
        raw = input("sensors: ").strip().split()
        try:
            values = validate_reading(raw)
        except ValueError as exc:
            print(f"    [x] {exc} - row not saved")
            continue
        append_sample(values, label)
        saved += 1
        print(f"    [ok] {normalise(label)} saved  ({saved} this session)")
    print(f"\nsaved {saved} sample(s). Re-check with:  python glove.py audit")
    return 0


# ── train ────────────────────────────────────────────────────────────────────
def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_split=2,
        random_state=42,
        n_jobs=1,          # 4 GB RAM machine: keep it single-threaded
    )


def cmd_train(args) -> int:
    import pickle

    df = load_dataset()
    if len(df) < 2:
        print(f"[!] need at least 2 rows, found {len(df)}. Run: python glove.py collect")
        return 1
    X = df[SENSORS].astype(float).to_numpy()
    y = df["label"].to_numpy()

    counts = pd.Series(y).value_counts()
    print(f"\n=== Training RandomForest ===")
    print(f"samples {len(df)}  |  features 5  |  classes {len(counts)}")

    # Honest evaluation: LOO always works, K-fold needs >=k samples per class.
    loo = cross_val_score(build_model(), X, y, cv=LeaveOneOut(), scoring="accuracy")
    print(f"\nleave-one-out accuracy : {loo.mean()*100:.1f}%  "
          f"({int(round(loo.mean()*len(loo)))}/{len(loo)} correct)")

    k = 5
    if (counts >= k).all():
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        cv = cross_val_score(build_model(), X, y, cv=skf, scoring="accuracy")
        print(f"{k}-fold stratified      : {cv.mean()*100:.1f}% +/- {cv.std()*100:.1f}%")
        print(f"per fold                 : {', '.join(f'{v*100:.0f}%' for v in cv)}")
    else:
        thin = [f"{lab}({n})" for lab, n in counts.items() if n < k]
        print(f"{k}-fold stratified      : skipped - too few samples per class {thin}")

    model = build_model().fit(X, y)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    meta = {
        "classes": sorted(set(y.tolist())),
        "features": SENSORS,
        "train_rows": int(len(df)),
        "loo_accuracy": round(float(loo.mean()), 4),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    imp = sorted(zip(SENSORS, model.feature_importances_), key=lambda t: -t[1])
    print("\nfeature importance:")
    for name, v in imp:
        print(f"  {name:<8}{v*100:>6.1f}%  {'#' * int(v * 40)}")

    if len(df) < MIN_PER_CLASS * len(counts):
        print(f"\n[!] Warning: {len(df)} rows for {len(counts)} classes is a demo, "
              f"not a trained model. Expect it to misfire on real hand data.")
    print(f"\nsaved: {os.path.basename(MODEL_FILE)} + {os.path.basename(META_FILE)}\n")
    return 0


def load_model():
    import pickle
    if not os.path.exists(MODEL_FILE):
        raise SystemExit("[!] no model yet. Run:  python glove.py train")
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    meta = {}
    if os.path.exists(META_FILE):
        with open(META_FILE, encoding="utf-8") as f:
            meta = json.load(f)
    if meta.get("features") and meta["features"] != SENSORS:
        raise SystemExit(f"[!] model was trained on {meta['features']}, not {SENSORS}")
    return model, meta


# ── predict ──────────────────────────────────────────────────────────────────
def predict_one(model, values: list[float]):
    X = np.asarray(values, dtype=float).reshape(1, -1)   # 2-D: no sklearn warning
    label = model.predict(X)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(max(model.predict_proba(X)[0]))
    return label, proba


def cmd_predict(args) -> int:
    model, meta = load_model()
    try:
        values = validate_reading(args.values)
    except ValueError as exc:
        print(f"[x] {exc}")
        return 1
    label, proba = predict_one(model, values)
    shown = " ".join(f"{name}={v:g}" for name, v in zip(SENSORS, values))
    conf = f"{proba*100:.0f}%" if proba is not None else "n/a"
    print(f"\n{shown}")
    print(f"-> {label}   confidence {conf}")
    if meta.get("loo_accuracy") is not None:
        print(f"   (model's own leave-one-out accuracy: {meta['loo_accuracy']*100:.1f}%)")
        if meta["loo_accuracy"] < 0.8:
            print("   [!] that is below 80% - treat every prediction as a guess")
    return 0


# ── live ─────────────────────────────────────────────────────────────────────
def read_serial(port: str, baud: int):
    """Yield 5 sensor values from an Arduino. pyserial is optional."""
    try:
        import serial
    except ImportError:
        raise SystemExit("[!] pyserial not installed:  pip install pyserial")
    with serial.Serial(port, baud, timeout=2) as conn:
        print(f"listening on {port} @ {baud}")
        while True:
            line = conn.readline().decode(errors="ignore").strip()
            if not line:
                continue
            try:
                yield validate_reading(line.replace(",", " ").split())
            except ValueError:
                print(f"    [x] ignored: {line!r}")


def simulate_stream(limit: int = 0):
    """No Arduino? Replay the recorded gestures so the pipeline can be shown."""
    df = load_dataset()
    if df.empty:
        raise SystemExit("[!] nothing recorded yet - cannot simulate")
    print("simulating recorded gestures" + (f" ({limit} readings)" if limit else " (Ctrl+C to stop)"))
    sent = 0
    while True:
        for _, row in df.sample(frac=1.0, random_state=int(time.time())).iterrows():
            truth = row["label"]
            vals = [float(row[c]) for c in SENSORS]
            jitter = [max(0.0, min(1023.0, v + np.random.normal(0, 25))) for v in vals]
            yield jitter, truth
            sent += 1
            if limit and sent >= limit:
                return
            time.sleep(0.6)


def cmd_live(args) -> int:
    model, meta = load_model()
    print(f"\n=== Live glove prediction ({'SIMULATED' if args.simulate else args.port}) ===")
    print(f"classes known: {', '.join(meta.get('classes', ['?']))}\n")

    if args.simulate:
        stream = simulate_stream(args.limit)
    else:
        stream = ((v, None) for v in read_serial(args.port, args.baud))

    hits = total = 0
    try:
        for item in stream:
            values, truth = item
            label, proba = predict_one(model, values)
            total += 1
            bar = f"{proba*100:3.0f}%" if proba is not None else "  - "
            extra = ""
            if truth is not None:
                good = label == truth
                hits += int(good)
                extra = f"   {'hit' if good else 'MISS (truth=' + truth + ')'}"
                extra += f"   running {hits}/{total} = {hits/total*100:.0f}%"
            reading = " ".join(f"{v:6.1f}" for v in values)
            print(f"  [{bar}] {reading} -> {label}{extra}")
    except KeyboardInterrupt:
        pass
    if total and hits is not None:
        rate = hits / total * 100
        print(f"\nstopped. matched {hits}/{total} of the simulated gestures = {rate:.0f}%")
        loo = (meta.get("loo_accuracy") or 0) * 100
        if rate - loo > 25:
            print(f"[!] {rate:.0f}% here vs {loo:.0f}% leave-one-out. The gap is the real")
            print("    story: the model MEMORISED those rows, it did not learn the")
            print("    gestures. Simulated replay always flatters a RandomForest.")
            print("    Judge it only by the leave-one-out number above.")
    return 0


# ── CLI ──────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="glove.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit", help="dataset quality report")
    sub.add_parser("collect", help="record new samples")
    sub.add_parser("train", help="train + evaluate + save the model")

    pr = sub.add_parser("predict", help="one reading -> label")
    pr.add_argument("values", nargs="*", help="Thumb Index Middle Ring Pinky")

    lv = sub.add_parser("live", help="continuous prediction")
    lv.add_argument("--simulate", action="store_true", help="replay recorded gestures")
    lv.add_argument("--limit", type=int, default=0, help="stop after N readings (0=endless)")
    lv.add_argument("--port", default="COM5", help="Arduino serial port")
    lv.add_argument("--baud", type=int, default=9600)

    args = p.parse_args(argv)
    return {"audit": cmd_audit, "collect": cmd_collect, "train": cmd_train,
            "predict": cmd_predict, "live": cmd_live}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
