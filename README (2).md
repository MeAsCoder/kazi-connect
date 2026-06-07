# Kazi Connect — Dashboard

A web dashboard wired to the trained skill/trade classifier. A customer types a request
("Need a plumber in Kasarani to fix a leaking pipe"); the model predicts the trade and the
engine ranks nearby workers by **skill match + distance + rating + job history**, with a
map and an explainable score breakdown.

## Files
| File | Purpose |
|------|---------|
| `app.py` | The Streamlit web UI. |
| `engine.py` | Model loading + matching logic (pure Python, reusable by an API). |
| `workers.csv` | Demo worker "database" (40 fundis across 8 trades & 15 estates). |
| `generate_workers.py` | Regenerates `workers.csv`. |
| `requirements.txt` | Dependencies. |

The app loads your trained `trade_classifier.joblib` if it can find one (it checks
`./artifacts/`, `../artifacts/`, `./`, or the `TRADE_MODEL_PATH` env var). **If no artifact
is found it trains one on the fly** from built-in synthetic data, so it always runs.

## Run locally

```bash
# from the folder containing app.py, with your conda env (kazi) active:
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501. Type a request, pick a location, click
**Find workers**.

To use the model you trained in the notebook, copy your artifact next to the app:

```
kazi-connect/
├── app.py
├── engine.py
├── workers.csv
├── requirements.txt
└── artifacts/
    └── trade_classifier.joblib   <- from your notebook / train.py
```

## Deploy free — Streamlit Community Cloud (recommended)

1. Put this folder in a **GitHub repo** (include `artifacts/trade_classifier.joblib`, or
   rely on the built-in fallback trainer).
2. Go to **https://share.streamlit.io** → sign in with GitHub → **New app**.
3. Pick your repo + branch, set **Main file path** to `app.py`, click **Deploy**.
4. It installs `requirements.txt` and gives you a public URL like
   `https://your-app.streamlit.app` — that's your live demo for the presentation.

### Alternative: Hugging Face Spaces
Create a new **Space** → SDK **Streamlit** → upload these files. Also free, also public.

## Wiring explained (for your report)
There is no separate backend/API here: the dashboard **is** a Python process that loads the
`.joblib` model directly and calls `engine.match()`. That is the simplest possible "wiring"
— the model and the web page share one process. If you later want a separate frontend
(React/mobile), wrap `engine.predict_trade()` / `engine.match()` in a FastAPI endpoint and
have the page call it over HTTP; `engine.py` is already written to support that.
