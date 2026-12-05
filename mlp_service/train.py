import os
import numpy as np, pandas as pd, joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from features import bandpass, extract

DATA = os.getenv("DATA_PATH", "data/ppg_signal.csv")
OUT = os.getenv("MODEL_PATH", "mlp_service/model.joblib")

df = pd.read_csv(DATA)
X, y = [], []
for wid, g in df.groupby("window_id"):
    g = g.sort_values("time")
    fs = int(round(1 / np.median(np.diff(g["time"].values))))
    X.append(extract(bandpass(g["signal"].values, fs), fs))   # FFT bilan tozalab, xususiyat olamiz
    y.append(g["label"].iloc[0])
X, y = np.array(X), np.array(y)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
model = make_pipeline(StandardScaler(),
                      MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800, random_state=42))
model.fit(Xtr, ytr)
pred = model.predict(Xte)
print("Test aniqligi:", round(accuracy_score(yte, pred), 3))
print(classification_report(yte, pred))
joblib.dump(model, OUT)
print("Model saqlandi:", OUT)
