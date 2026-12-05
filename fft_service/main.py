import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="FFT service")

class In(BaseModel):
    signal: list[float]
    fs: float
    low: float = 0.5
    high: float = 8.0

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/filter")
def filt(d: In):
    x = np.array(d.signal)
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / d.fs)
    mag = np.abs(X) / n * 2
    keep = (f >= d.low) & (f <= d.high)

    # shovqinni aniqlash: polosadan tashqari eng kuchli tashkil etuvchilar
    hi = f > d.high
    hi_i = np.argmax(np.where(hi, mag, 0))
    lo = (f > 0) & (f < d.low)
    noise = {
        "highfreq_peak_hz": float(f[hi_i]),
        "highfreq_peak_amp": float(mag[hi_i]),
        "baseline_drift_amp": float(mag[lo].max()) if lo.any() else 0.0,
        "dc_offset": float(np.mean(x)),
    }

    Xf = X * keep
    filtered = np.fft.irfft(Xf, n=n)
    m = f <= 60
    return {
        "filtered": filtered.tolist(),
        "noise": noise,
        "freqs": f[m].tolist(),
        "mag_raw": mag[m].tolist(),
        "mag_filtered": (np.abs(Xf) / n * 2)[m].tolist(),
    }
