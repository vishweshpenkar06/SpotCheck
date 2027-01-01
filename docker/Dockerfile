# CPU image for the SpotCheck API (identify endpoint). Live screen runs natively (needs host camera).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPOTCHECK_HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 spotcheck

WORKDIR /app
COPY pyproject.toml README.md THIRD_PARTY_NOTICES.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY app ./app

RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e . \
    && chown -R spotcheck:spotcheck /app

USER spotcheck
EXPOSE 8000
# Data, checkpoints and calibration are mounted read-only at runtime; nothing is baked into the image.
CMD ["uvicorn", "spotcheck.api:app", "--host", "0.0.0.0", "--port", "8000"]
