

FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgles2 \
    libglib2.0-0 \
    libgl1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download the trained model from Google Drive
RUN pip install --no-cache-dir gdown && \
    gdown --fuzzy "https://drive.google.com/file/d/1Zb2kK6v21-n3xrgKEQJC1M_NOmIg9DDO/view?usp=drive_link" \
    -O models/trained_model.pkl

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-10000}"]
