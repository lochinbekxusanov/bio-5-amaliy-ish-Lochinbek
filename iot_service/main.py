import os
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="IoT service")
df = pd.read_csv(os.getenv("DATA_PATH", "data/ppg_signal.csv"))
windows = {int(k): g.sort_values("time") for k, g in df.groupby("window_id")}
ids = sorted(windows)
state = {"i": 0}

def pack(wid):
    g = windows[wid]
    fs = int(round(1 / np.median(np.diff(g["time"].values))))
    return {"window_id": wid, "fs": fs, "true_label": str(g["label"].iloc[0]),
            "signal": g["signal"].astype(float).tolist()}

@app.get("/health")
def health():
    return {"status": "ok", "windows": len(ids)}

@app.get("/signal/next")
def next_signal():
    wid = ids[state["i"] % len(ids)]
    state["i"] += 1
    return pack(wid)

@app.get("/signal/{window_id}")
def get_signal(window_id: int):
    if window_id not in windows:
        raise HTTPException(404, "window topilmadi")
    return pack(window_id)
