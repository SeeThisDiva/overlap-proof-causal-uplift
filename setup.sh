#!/usr/bin/env bash
set -euo pipefail

echo "=== Initializing causal-uplift-ope environment ==="

if [ ! -d ".git" ]; then
  git init
fi

mkdir -p data/raw/criteo data/raw/obd data/processed reports figures

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

VENV_PY=".venv/bin/python"
if [ ! -x "${VENV_PY}" ]; then
  echo "ERROR: Expected virtualenv interpreter at ${VENV_PY}" >&2
  exit 1
fi

"${VENV_PY}" -m pip install --upgrade pip
"${VENV_PY}" -m pip install -r requirements.txt

# Install CPU-only torch required by obp/utils.py (top-level `import torch`),
# then install obp==0.5.7 with --ignore-requires-python --no-deps because its
# metadata declares >=3.8,<3.11 and pins legacy NumPy/scikit-learn/Torch versions.
# Note: src/causal/obp_compat.py overrides OpenBanditDataset.pre_process() cleanly
# for pandas 3.x (fixes `drop(columns=[...], axis=1)`) without mutating site-packages.
"${VENV_PY}" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
"${VENV_PY}" -m pip install --ignore-requires-python --no-deps obp==0.5.7

# Copy bundled Open Bandit Dataset (OBD) files into data/raw/obd without importing
# obp top-level modules (avoids triggering any optional runtime side effects).
"${VENV_PY}" - <<'PY'
import importlib.util
import pathlib
import shutil

spec = importlib.util.find_spec("obp")
if spec is None or not spec.submodule_search_locations:
    print("WARNING: Could not locate installed obp package; skipping OBD copy.")
else:
    obp_root = pathlib.Path(list(spec.submodule_search_locations)[0])
    src = obp_root / "dataset" / "obd"
    dst = pathlib.Path("data/raw/obd")
    dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
        files = sorted(p for p in dst.rglob("*") if p.is_file() and p.name != ".gitkeep")
        print(f"Copied OBD sample assets from {src} -> {dst} ({len(files)} files).")
    else:
        print(f"WARNING: Bundled OBD directory not found at {src}.")
PY

echo "=== Setup complete ==="
echo "Note: OBD loading uses src/causal/obp_compat.py for pandas 3.x compatibility."
echo "Next steps:"
echo "  make test            # run pytest suite"
echo "  make reproduce-fast  # run Phases 1-7 skipping Criteo resampling"
echo "  make reproduce       # run full Phases 1-7 pipeline + pytest"
echo "  make app             # launch Streamlit budget simulator"
