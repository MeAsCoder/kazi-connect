# Skill / Trade Classifier — ML Lifecycle

The trainable AI component of **Kazi Connect**: a text classifier that maps a free-text
job post or worker profile to an occupation/trade. It plugs into the matching backend as
an auto-tagger and a candidate pre-filter (run it *before* the embedding similarity step).

## Files
| File | Purpose |
|------|---------|
| `skill_classifier.ipynb` | Full lifecycle: fetch → EDA → train → evaluate → interpret → domain-adapt → export. Start here. |
| `train.py` | Non-interactive, reproducible training. Produces `artifacts/`. |
| `model.py` | Deployable inference module — `predict_trade(text)`. |
| `requirements-ml.txt` | Dependencies. |

## Quick start

```bash
pip install -r requirements-ml.txt

# Option A — interactive: open the notebook (Jupyter or Colab) and run all cells.
jupyter notebook skill_classifier.ipynb

# Option B — script: train both models (needs Kaggle credentials for the resume model)
python train.py
# ...or train only the platform's trades model, no Kaggle needed:
python train.py --skip-resume

# Inference
python model.py
```

## Kaggle credentials
`kagglehub` needs Kaggle auth to download the resume dataset:
- **Colab:** `import kagglehub; kagglehub.login()`
- **Local:** download `kaggle.json` from your Kaggle account settings into `~/.kaggle/`,
  or set `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

## What gets trained
1. **Resume → occupation classifier** on the real
   [`snehaanbhawal/resume-dataset`](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
   (2,484 resumes, 24 categories). TF-IDF (1–2 grams) + Linear SVM, compared against
   Logistic Regression. This validates the technique on **real, labelled data**.
2. **Trade classifier** on a **synthetic Kenyan-trades corpus** (plumber, electrician,
   mason, painter, welder, carpenter, cleaner, driver). This is what the live platform
   serves, because no public dataset of Kenyan informal trades exists — a documented
   limitation, not an oversight. Replace the synthetic generator with **real posts from
   the platform** as they accumulate (data flywheel).

## Deploying into the platform
Ship `artifacts/trade_classifier.joblib` + `model.py` inside the backend image and add:

```python
import model
@router.post("/predict-trade")
def predict_trade(payload):  # {"text": "..."}
    return model.predict_trade(payload.text)
```

Set `TRADE_MODEL_PATH` if the artifact lives elsewhere.
