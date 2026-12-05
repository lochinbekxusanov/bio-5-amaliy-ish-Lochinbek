import os, time
import requests, pandas as pd, streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="PPG mikroxizmatlar", layout="wide")
st.title("PPG signal: IoT → FFT → MLP → Dashboard")

auto = st.sidebar.checkbox("Avtomatik yangilash (har 3 s)")
manual = st.sidebar.button("Keyingi signalni olish")
try:
    st.sidebar.json(requests.get(API + "/health", timeout=3).json())
except Exception:
    st.sidebar.error("API Gateway ishlamayapti")

if manual or auto or "last" not in st.session_state:
    try:
        st.session_state.last = requests.post(API + "/process", timeout=30).json()
    except Exception as e:
        st.error(f"Xato: {e}")

r = st.session_state.get("last")
if r:
    p = r["prediction"]
    ok = p["label"] == r["true_label"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MLP bashorati", p["label"])
    c2.metric("Haqiqiy sinf", r["true_label"], "to'g'ri" if ok else "xato",
              delta_color="normal" if ok else "inverse")
    c3.metric("Yurak urishi (bpm)", round(p["features"]["hr_bpm"], 1))
    c4.metric("Ishonch", f"{p['confidence']*100:.1f}%")

    a, b = st.columns(2)
    a.subheader("Signal: xom va FFT bilan tozalangan")
    a.line_chart(pd.DataFrame({"xom": r["raw"], "tozalangan": r["filtered"]}, index=r["time"]))
    b.subheader("Spektr (Hz)")
    b.line_chart(pd.DataFrame({"xom": r["mag_raw"], "tozalangan": r["mag_filtered"]}, index=r["freqs"]))

    c, d = st.columns(2)
    c.subheader("Sinf ehtimolliklari")
    c.bar_chart(pd.Series(p["probabilities"]))
    d.subheader("Aniqlangan shovqin")
    d.json(r["noise"])

st.subheader("Tasniflash tarixi")
try:
    h = pd.DataFrame(requests.get(API + "/history", timeout=5).json())
    if not h.empty:
        st.caption(f"Aniqlik: {h['togri'].mean()*100:.1f}%  ({len(h)} ta signal)")
        st.dataframe(h, use_container_width=True)
except Exception:
    pass

if auto:
    time.sleep(3)
    st.rerun()
