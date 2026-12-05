import os
import joblib, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from features import extract

app = FastAPI(title="MLP service")
model = joblib.load(os.getenv("MODEL_PATH", "mlp_service/model.joblib"))
NAMES = ["hr_bpm", "peak_ratio", "harmonic2_ratio", "spectral_entropy", "std"]

class In(BaseModel):
    signal: list[float]      # FFT xizmati tozalagan signal
    fs: float

@app.get("/health")
def health():
    return {"status": "ok", "classes": list(model.classes_)}

@app.post("/classify")
def classify(d: In):
    feats = extract(np.array(d.signal), d.fs)
    proba = model.predict_proba([feats])[0]
    i = int(np.argmax(proba))
    return {
        "label": str(model.classes_[i]),
        "confidence": float(proba[i]),
        "probabilities": {str(c): float(p) for c, p in zip(model.classes_, proba)},
        "features": dict(zip(NAMES, map(float, feats))),
    }
