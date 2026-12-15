FROM node:22-bookworm-slim AS web
WORKDIR /src
COPY web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FITAGENT_INDEX_DIR=/index FITAGENT_MODEL_PROVIDER=go
COPY pyproject.toml ./
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['dependencies'],sep=chr(10))" >/tmp/deps && pip install --no-cache-dir -r /tmp/deps
COPY README.md alembic.ini ./
COPY fitagent/ fitagent/
COPY alembic/ alembic/
RUN useradd --uid 10001 --create-home fitagent
COPY --from=web /src/dist/ /app/static/
COPY deploy/asgi.py ./
USER fitagent
EXPOSE 8000
CMD ["uvicorn", "asgi:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-server-header"]
