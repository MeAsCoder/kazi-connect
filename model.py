"""Deployable inference module for the Kazi Connect skill/trade classifier."""
import os
import joblib
import numpy as np
import re

_MODEL_PATH = os.environ.get("TRADE_MODEL_PATH", "artifacts/trade_classifier.joblib")
_model = None


def _clean(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _load():
    global _model
    if _model is None:
        _model = joblib.load(_MODEL_PATH)
    return _model


def predict_trade(text: str) -> dict:
    """Return {'trade': str, 'confidence': float, 'ranked': [(trade, score), ...]}."""
    model = _load()
    cleaned = _clean(text)
    pred = str(model.predict([cleaned])[0])
    # LinearSVC exposes decision_function (margins), not probabilities.
    scores = model.decision_function([cleaned])[0]
    classes = model.named_steps["clf"].classes_
    order = np.argsort(scores)[::-1]
    # squash the top margin into a rough 0-1 confidence
    conf = float(1 / (1 + np.exp(-scores[order[0]])))
    return {"trade": pred, "confidence": round(conf, 3),
            "ranked": [(str(classes[i]), round(float(scores[i]), 3)) for i in order[:3]]}


if __name__ == "__main__":
    for q in ["Need a plumber in Kasarani to fix a leaking pipe",
              "rewire the house and fix the power"]:
        print(q, "->", predict_trade(q))
