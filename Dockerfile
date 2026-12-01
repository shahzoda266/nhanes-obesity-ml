# Fully containerised, reproducible environment for the notebook, tests and app.
# Build:  docker build -t nhanes-obesity-ml .
# App:    docker run -p 8501:8501 nhanes-obesity-ml
# Tests:  docker run nhanes-obesity-ml uv run pytest
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
WORKDIR /app

# Install the exact locked dependency versions first (cached layer)
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

COPY . .
EXPOSE 8501
CMD ["uv", "run", "streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
