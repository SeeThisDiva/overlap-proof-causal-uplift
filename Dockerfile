FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 is required by LightGBM on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --ignore-requires-python --no-deps obp==0.5.7

COPY src/ src/
COPY app/ app/
COPY configs/ configs/
COPY reports/ reports/
COPY README.md ./

RUN pip install --no-deps -e . \
    && mkdir -p data/raw/obd data/processed \
    && python -c "import importlib.util, pathlib, shutil; spec = importlib.util.find_spec('obp'); pkg = pathlib.Path(spec.submodule_search_locations[0]) / 'dataset' / 'obd'; shutil.copytree(pkg, pathlib.Path('data/raw/obd'), dirs_exist_ok=True)" \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.causal.api:app", "--host", "0.0.0.0", "--port", "8000"]
