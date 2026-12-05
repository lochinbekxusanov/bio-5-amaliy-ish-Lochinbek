FROM python:3.11-slim
WORKDIR /app
COPY mlp_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY mlp_service/features.py mlp_service/train.py mlp_service/main.py ./
COPY data/ppg_signal.csv /data/ppg_signal.csv
ENV DATA_PATH=/data/ppg_signal.csv
ENV MODEL_PATH=/app/model.joblib
RUN python train.py
EXPOSE 8003
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003"]
