import os, time
import requests
from fastapi import FastAPI, HTTPException

app = FastAPI(title="API Gateway")
IOT = os.getenv("IOT_URL", "http://localhost:8001")
FFT = os.getenv("FFT_URL", "http://localhost:8002")
MLP = os.getenv("MLP_URL", "http://localhost:8003")
history = []

def call(method, url, **kw):
    try:
        r = requests.request(method, url, timeout=15, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise HTTPException(502, f"{url} xizmati xatosi: {e}")

@app.get("/health")
def health():
    out = {}
    for name, url in [("iot", IOT), ("fft", FFT), ("mlp", MLP)]:
        try:
            out[name] = requests.get(url + "/health", timeout=3).json()["status"]
        except Exception:
            out[name] = "down"
    return out

@app.post("/process")
def process():
    raw = call("GET", f"{IOT}/signal/next")                                        # 1) IoT
    flt = call("POST", f"{FFT}/filter", json={"signal": raw["signal"], "fs": raw["fs"]})  # 2) FFT
    cls = call("POST", f"{MLP}/classify", json={"signal": flt["filtered"], "fs": raw["fs"]})  # 3) MLP
    n = len(raw["signal"])
    result = {
        "window_id": raw["window_id"], "fs": raw["fs"], "true_label": raw["true_label"],
        "time": [i / raw["fs"] for i in range(n)],
        "raw": raw["signal"], "filtered": flt["filtered"],
        "noise": flt["noise"], "freqs": flt["freqs"],
        "mag_raw": flt["mag_raw"], "mag_filtered": flt["mag_filtered"],
        "prediction": cls,
    }
    history.append({
        "vaqt": time.strftime("%H:%M:%S"), "window_id": raw["window_id"],
        "haqiqiy": raw["true_label"], "bashorat": cls["label"],
        "ishonch": round(cls["confidence"], 3), "HR (bpm)": round(cls["features"]["hr_bpm"], 1),
        "togri": raw["true_label"] == cls["label"],
    })
    del history[:-200]
    return result

@app.get("/history")
def get_history(limit: int = 30):
    return history[-limit:][::-1]
