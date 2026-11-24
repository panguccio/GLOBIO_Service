# FROM ubuntu:latest
# devo costruire su ubuntu o su python?
FROM python:3.12-slim
LABEL authors="anna"

WORKDIR /app

# copia e scarica tutte le dipendenze
COPY requirements.txt .

RUN pip3 install --no-cache-dir -r requirements.txt

COPY src .

ENV DEBUG=False
ENV PORT=5000
ENV LOG_FILE=/data/logs/logs.txt

# per ora non c'è app.py
CMD ["python3", "app.py"]
# ENTRYPOINT ["top", "-b"]