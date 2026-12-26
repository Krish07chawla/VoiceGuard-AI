FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY voiceguard ./voiceguard
COPY web ./web
COPY artifacts ./artifacts
COPY browser/dist/models/ishiki-*.bin browser/dist/models/ecapa-*.bin browser/dist/models/ecapa.json ./browser/dist/models/
ENV VOICEGUARD_ARTIFACTS=/app/artifacts
EXPOSE 7860
CMD ["uvicorn","voiceguard.api:app","--host","0.0.0.0","--port","7860"]
