"""Reproducible, non-interactive training for the skill/trade classifier.

Trains two models:
  1. A resume->occupation classifier on the real Kaggle dataset (validates the
     technique on real data).
  2. A trade classifier on a synthetic Kenyan-trades corpus (what the platform serves).

Outputs to ./artifacts: trade_classifier.joblib, resume_classifier.joblib, metadata.json

Usage:
    python train.py                 # fetch real data via kagglehub + train both
    python train.py --skip-resume   # train only the trades model (no Kaggle needed)
"""
import argparse
import glob
import json
import os
import random
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def build_pipeline(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000,
                                  sublinear_tf=True, stop_words="english")),
        ("clf", clf),
    ])


def train_resume_model():
    import pandas as pd
    import kagglehub

    path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")
    csv = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)[0]
    df = pd.read_csv(csv)
    df["text"] = df["Resume_str"].map(clean_text)
    df = df[df["text"].str.len() > 0]

    Xtr, Xte, ytr, yte = train_test_split(
        df["text"], df["Category"], test_size=0.2,
        stratify=df["Category"], random_state=RANDOM_STATE)

    best, best_f1, best_name = None, -1, None
    for name, clf in [("LinearSVC", LinearSVC(class_weight="balanced")),
                      ("LogReg", LogisticRegression(max_iter=2000, class_weight="balanced"))]:
        pipe = build_pipeline(clf)
        pipe.fit(Xtr, ytr)
        f1 = f1_score(yte, pipe.predict(Xte), average="macro")
        print(f"[resume] {name}: macroF1={f1:.3f}")
        if f1 > best_f1:
            best, best_f1, best_name = pipe, f1, name
    print(f"[resume] best: {best_name} (macroF1={best_f1:.3f})")
    return best, best_name, best_f1, sorted(df["Category"].unique())


def make_trades_dataset():
    TRADE_VOCAB = {
        "plumber": ["leaking pipe", "fix the tap", "blocked drainage", "burst pipe",
                    "install water tank", "sink not draining", "toilet repair"],
        "electrician": ["electrical wiring", "fix the power", "install sockets",
                        "rewire the house", "circuit breaker tripping", "solar installation"],
        "mason": ["build a wall", "plastering", "bricklaying", "lay foundation",
                  "concrete slab", "perimeter wall", "construction work"],
        "painter": ["paint the house", "repaint walls", "wall finishing",
                    "exterior painting", "waterproof coating", "decorate the room"],
        "welder": ["weld a gate", "make window grills", "metal fabrication",
                   "steel door", "repair the gate", "fabricate a staircase"],
        "carpenter": ["make furniture", "fix the door", "build cabinets",
                      "wood finishing", "kitchen cabinets", "repair the wardrobe"],
        "cleaner": ["house cleaning", "deep clean", "office cleaning",
                    "laundry and ironing", "post construction cleaning", "fumigation"],
        "driver": ["need a driver", "delivery within town", "school run",
                   "airport pickup", "moving house items", "transport goods"],
    }
    locs = ["Kasarani", "Umoja", "Westlands", "Embakasi", "Kibera", "Donholm",
            "Roysambu", "Kahawa", "South B", "Kilimani"]
    times = ["tomorrow morning", "this weekend", "today", "next week", "urgently"]
    rows = []
    for trade, phrases in TRADE_VOCAB.items():
        for _ in range(150):
            p, loc, t = random.choice(phrases), random.choice(locs), random.choice(times)
            post = random.choice([
                f"Need a {trade} in {loc} to {p} {t}.",
                f"Looking for someone to {p} in {loc} {t}.",
                f"{p} {t} in {loc}, who can help?",
                f"I want to {p}. Location {loc}. {t}.",
            ])
            rows.append((clean_text(post), trade))
    random.shuffle(rows)
    return rows


def train_trade_model():
    rows = make_trades_dataset()
    X = [r[0] for r in rows]
    y = [r[1] for r in rows]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=RANDOM_STATE)
    pipe = build_pipeline(LinearSVC(class_weight="balanced"))
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    print(f"[trades] acc={accuracy_score(yte, pred):.3f} "
          f"macroF1={f1_score(yte, pred, average='macro'):.3f}")
    print(classification_report(yte, pred))
    return pipe, sorted(set(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-resume", action="store_true",
                    help="skip the Kaggle resume model (train only the trades model)")
    args = ap.parse_args()

    os.makedirs("artifacts", exist_ok=True)
    meta = {"vectorizer": "tfidf(1,2)"}

    trade_model, trade_classes = train_trade_model()
    joblib.dump(trade_model, "artifacts/trade_classifier.joblib")
    meta["trade_classes"] = trade_classes

    if not args.skip_resume:
        try:
            resume_model, name, f1, classes = train_resume_model()
            joblib.dump(resume_model, "artifacts/resume_classifier.joblib")
            meta.update({"best_resume_model": name, "resume_macro_f1": round(f1, 3),
                         "resume_classes": classes})
        except Exception as e:
            print(f"[resume] skipped ({e}). Run with Kaggle credentials to include it.")

    with open("artifacts/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved artifacts:", os.listdir("artifacts"))


if __name__ == "__main__":
    main()
