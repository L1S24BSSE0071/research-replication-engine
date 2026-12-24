FROM python:3.12-slim
WORKDIR /app

# System tools for optional capabilities:
# - tesseract-ocr: OCR fallback for scanned PDFs (health check looks for
#   the `tesseract` binary; PyMuPDF renders pages, so no poppler needed)
# - docker CLI client only (no daemon): the runner shells out to
#   `docker info/build/run`; it talks to the host daemon only when the
#   socket is mounted via docker-compose.override.yml (opt-in, see README)
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*
COPY --from=docker:27-cli /usr/local/bin/docker /usr/local/bin/docker

COPY requirements.txt ./
# pytesseract + Pillow complete the OCR path; redis enables REDIS_URL
# queue mode without a rebuild. (See requirements-optional.txt.)
RUN pip install --no-cache-dir -r requirements.txt pytesseract Pillow redis
COPY app ./app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
