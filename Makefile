.PHONY: setup lint typecheck test check reproduce reproduce-fast api app docker-build clean

ifeq ($(OS),Windows_NT)
PYTHON := .venv/Scripts/python.exe
PYTEST := .venv/Scripts/pytest.exe
RUFF := .venv/Scripts/ruff.exe
MYPY := .venv/Scripts/mypy.exe
STREAMLIT := .venv/Scripts/streamlit.exe
UVICORN := .venv/Scripts/uvicorn.exe
SETUP_CMD := python -c "import pathlib; [pathlib.Path(d).mkdir(parents=True, exist_ok=True) for d in ('data/raw/criteo', 'data/raw/obd', 'data/processed', 'reports', 'figures')]" && python -m venv .venv && "$(PYTHON)" -m pip install --upgrade pip && "$(PYTHON)" -m pip install -r requirements.txt && "$(PYTHON)" -m pip install ruff mypy types-PyYAML && "$(PYTHON)" -m pip install torch --index-url https://download.pytorch.org/whl/cpu && "$(PYTHON)" -m pip install --ignore-requires-python --no-deps obp==0.5.7 && "$(PYTHON)" -m pip install --no-deps -e . && "$(PYTHON)" -c "import importlib.util, pathlib, shutil; spec = importlib.util.find_spec('obp'); src = pathlib.Path(list(spec.submodule_search_locations)[0]) / 'dataset' / 'obd' if spec and spec.submodule_search_locations else None; dst = pathlib.Path('data/raw/obd'); dst.mkdir(parents=True, exist_ok=True); (shutil.copytree(src, dst, dirs_exist_ok=True), print('Copied OBD assets to', dst)) if src and src.is_dir() else print('WARNING: obp/dataset/obd not found')"
else
PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy
STREAMLIT := .venv/bin/streamlit
UVICORN := .venv/bin/uvicorn
SETUP_CMD := chmod +x setup.sh && ./setup.sh
endif

setup:
	$(SETUP_CMD)

lint:
	"$(RUFF)" check src tests app

typecheck:
	"$(MYPY)" src

test:
	"$(PYTEST)" -v tests/

check: lint typecheck test

reproduce:
	"$(PYTHON)" -m src.causal.run_all
	"$(PYTEST)" -v tests/

reproduce-fast:
	"$(PYTHON)" -m src.causal.run_all --skip-criteo-sample
	"$(PYTEST)" -v tests/

api:
	"$(UVICORN)" src.causal.api:app --host 0.0.0.0 --port 8000

app:
	"$(STREAMLIT)" run app/simulator.py

docker-build:
	docker build -t causal-uplift-ope:latest .

clean:
	"$(PYTHON)" -c "import pathlib, shutil; root = pathlib.Path('.'); [shutil.rmtree(p, ignore_errors=True) for p in list(root.rglob('__pycache__')) + [root / '.pytest_cache', root / '.mypy_cache', root / '.ruff_cache'] if '.venv' not in p.parts and p.is_dir()]"
