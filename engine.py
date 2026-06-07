"""Kazi Connect engine — model loading + matching logic.

Kept free of Streamlit so it can be unit-tested and reused by a FastAPI backend.
The dashboard (app.py) imports from here.
"""
import math
import os
import random
import re

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- model loading
_MODEL = None

# Candidate locations for the trained artifact (local run vs. committed in repo).
_MODEL_PATHS = [
    os.environ.get("TRADE_MODEL_PATH", ""),
    "artifacts/trade_classifier.joblib",
    "../artifacts/trade_classifier.joblib",
    "trade_classifier.joblib",
]

# Single source of truth for the trades vocabulary. Used by the fallback trainer
# here AND should mirror train.py if you retrain. Enriched with common real-world
# Kenyan phrasings (roof leaks, no power, mabati, gypsum, etc.). Note that roof
# work deliberately appears under mason / welder / carpenter because it maps to
# different trades depending on the roof type — this is what makes such queries
# "ambiguous" and triggers the be-more-specific prompt.
TRADE_VOCAB = {
    "plumber": [
        "leaking pipe", "fix the tap", "blocked drainage", "burst pipe",
        "install water tank", "sink not draining", "toilet repair", "no water",
        "water heater not working", "shower not working", "sewer blockage",
        "fix the cistern", "kitchen sink leaking", "water meter leaking",
    ],
    "electrician": [
        "electrical wiring", "fix the power", "install sockets", "rewire the house",
        "circuit breaker tripping", "solar installation", "no electricity",
        "fix the lights", "install security lights", "power keeps going off",
        "fix the electricity meter", "install ceiling fan", "wiring fault",
        "install water heater wiring",
    ],
    "mason": [
        "build a wall", "plastering", "bricklaying", "lay foundation",
        "concrete slab", "perimeter wall", "construction work", "fix the roof",
        "leaking roof", "roof repair", "waterproof the roof", "ceiling leaking",
        "fix cracked wall", "tiling the floor", "cabro paving", "septic tank",
        "concrete roof leaking",
    ],
    "painter": [
        "paint the house", "repaint walls", "wall finishing", "exterior painting",
        "waterproof coating", "decorate the room", "paint the gate",
        "ceiling painting", "skim coat the walls", "repaint the office",
    ],
    "welder": [
        "weld a gate", "make window grills", "metal fabrication", "steel door",
        "repair the gate", "fabricate a staircase", "mabati roofing",
        "iron sheet roof leaking", "fix the gate hinge", "make a metal door",
        "welding the fence", "fix the mabati roof",
    ],
    "carpenter": [
        "make furniture", "fix the door", "build cabinets", "wood finishing",
        "kitchen cabinets", "repair the wardrobe", "roof timber", "roof trusses",
        "fix the ceiling boards", "install gypsum ceiling", "make a bed",
        "fix wooden floor", "fit the door frame", "wooden roof leaking",
    ],
    "cleaner": [
        "house cleaning", "deep clean", "office cleaning", "laundry and ironing",
        "post construction cleaning", "fumigation", "sofa cleaning",
        "carpet cleaning", "move out cleaning", "garden cleaning",
    ],
    "driver": [
        "need a driver", "delivery within town", "school run", "airport pickup",
        "moving house items", "transport goods", "personal driver",
        "pick up luggage", "moving to a new house",
    ],
}


def _clean(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _train_fallback_model():
    """Train the trades classifier from the synthetic vocabulary if no artifact is
    found. Mirrors train.py so the app is self-contained and always deployable."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    locs = ["Kasarani", "Umoja", "Westlands", "Embakasi", "Kibera", "Donholm"]
    times = ["tomorrow morning", "this weekend", "today", "next week", "urgently"]
    rng = random.Random(42)
    X, y = [], []
    for trade, phrases in TRADE_VOCAB.items():
        for _ in range(180):
            p, loc, t = rng.choice(phrases), rng.choice(locs), rng.choice(times)
            post = rng.choice([
                f"Need a {trade} in {loc} to {p} {t}.",
                f"Looking for someone to {p} in {loc} {t}.",
                f"{p} {t} in {loc}, who can help?",
                f"my {p} please come to {loc} {t}",
            ])
            X.append(_clean(post)); y.append(trade)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  stop_words="english")),
        ("clf", LinearSVC(class_weight="balanced")),
    ])
    pipe.fit(X, y)
    return pipe


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    for p in _MODEL_PATHS:
        if p and os.path.exists(p):
            _MODEL = joblib.load(p)
            return _MODEL
    _MODEL = _train_fallback_model()  # deploy-safe fallback
    return _MODEL


# If the top trade only narrowly beats the runner-up, the query is ambiguous and
# the UI should ask the user to be more specific.
AMBIGUITY_GAP = 0.6
AMBIGUITY_CONF = 0.6


def predict_trade(text: str) -> dict:
    model = load_model()
    cleaned = _clean(text)
    pred = str(model.predict([cleaned])[0])
    scores = model.decision_function([cleaned])[0]
    classes = model.named_steps["clf"].classes_
    order = np.argsort(scores)[::-1]
    conf = float(1 / (1 + np.exp(-scores[order[0]])))
    ranked = [(str(classes[i]), float(scores[i])) for i in order]
    gap = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 99.0
    ambiguous = (conf < AMBIGUITY_CONF) or (gap < AMBIGUITY_GAP)
    return {"trade": pred, "confidence": round(conf, 3), "ranked": ranked,
            "gap": round(gap, 3), "ambiguous": ambiguous,
            "alternatives": [t for t, _ in ranked[1:3]]}


# ---------------------------------------------------------------- geo + workers
NEIGHBORHOODS = {
    "Kasarani": (-1.2196, 36.8966), "Roysambu": (-1.2167, 36.8833),
    "Umoja": (-1.2833, 36.8917), "Embakasi": (-1.3167, 36.9000),
    "Kibera": (-1.3133, 36.7892), "Westlands": (-1.2649, 36.8050),
    "Kilimani": (-1.2906, 36.7833), "Karen": (-1.3197, 36.7085),
    "Donholm": (-1.2920, 36.8870), "Ruaka": (-1.2050, 36.7800),
    "Kahawa": (-1.1830, 36.9230), "South B": (-1.3080, 36.8350),
    "Lavington": (-1.2790, 36.7700), "Ngara": (-1.2730, 36.8300),
    "CBD": (-1.2864, 36.8172),
}


def geocode(neighborhood: str):
    return NEIGHBORHOODS.get(neighborhood, NEIGHBORHOODS["CBD"])


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_workers(path="workers.csv"):
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(__file__), "workers.csv")
    return pd.read_csv(path)


# ---------------------------------------------------------------- matching
WEIGHTS = {"skill": 0.40, "distance": 0.25, "rating": 0.20, "completion": 0.15}


def _score_worker(w, predicted, clat, clng, skill):
    dist = haversine_km(clat, clng, w["lat"], w["lng"])
    proximity = math.exp(-dist / 8.0)
    rating = (w["avg_rating"] / 5.0) if w["rating_count"] > 0 else 0.6
    completion = (w["jobs_completed"] / w["jobs_accepted"]) if w["jobs_accepted"] > 0 else 0.7
    score = (WEIGHTS["skill"] * skill + WEIGHTS["distance"] * proximity
             + WEIGHTS["rating"] * rating + WEIGHTS["completion"] * completion)
    return {
        "name": w["name"], "trade": w["trade"], "skills": w["skills"],
        "neighborhood": w["neighborhood"], "phone": str(w["phone"]),
        "lat": float(w["lat"]), "lng": float(w["lng"]),
        "hourly_rate": int(w["hourly_rate"]),
        "experience_years": int(w["experience_years"]),
        "avg_rating": float(w["avg_rating"]), "rating_count": int(w["rating_count"]),
        "available_days": w["available_days"],
        "distance_km": round(dist, 1),
        "match_percent": round(score * 100, 1),
        "breakdown": {
            "skill": round(WEIGHTS["skill"] * skill, 3),
            "distance": round(WEIGHTS["distance"] * proximity, 3),
            "rating": round(WEIGHTS["rating"] * rating, 3),
            "completion": round(WEIGHTS["completion"] * completion, 3),
        },
    }


def match(query: str, customer_neighborhood: str, workers: pd.DataFrame, top_n: int = 5):
    """Return (prediction_dict, ranked_results list).

    Results are restricted to workers of the model-predicted trade, so an
    electrician never shows up under a plumbing query. Only if NO worker of the
    predicted trade exists do we fall back to scoring everyone (so the user always
    gets something).
    """
    pred = predict_trade(query)
    predicted = pred["trade"]
    clat, clng = geocode(customer_neighborhood)

    same_trade = workers[workers["trade"] == predicted]

    if len(same_trade) > 0:
        results = [_score_worker(w, predicted, clat, clng, skill=1.0)
                   for _, w in same_trade.iterrows()]
    else:
        # No worker registered for this trade — score everyone with a soft skill
        # signal so we still return the closest alternatives.
        rank_pos = {t: i for i, (t, _) in enumerate(pred["ranked"])}
        results = []
        for _, w in workers.iterrows():
            pos = rank_pos.get(w["trade"], 99)
            skill = 0.5 if pos <= 2 else 0.1
            results.append(_score_worker(w, predicted, clat, clng, skill))

    results.sort(key=lambda r: r["match_percent"], reverse=True)
    return pred, results[:top_n]