FROM python:3.11-slim
WORKDIR /app
COPY iot_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY iot_service/main.py .
COPY data/ppg_signal.csv /data/ppg_signal.csv
ENV DATA_PATH=/data/ppg_signal.csv
EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
