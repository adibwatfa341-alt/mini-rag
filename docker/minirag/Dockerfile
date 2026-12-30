FROM ghcr.io/astral-sh/uv:0.6.14-python3.10-bookworm

WORKDIR /app

COPY src/requirements.txt .

RUN uv pip install -r requirements.txt --system

COPY src/ .

# Migrations run once in the "migrate" service of docker-compose.yml
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
