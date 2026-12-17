FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
COPY src ./src
COPY config ./config
RUN uv sync --frozen --no-dev

CMD ["uv", "run", "--frozen", "--no-dev", "uvicorn", "agent_gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
