#!/usr/bin/env bash
# One-command launcher for Ubuntu / WSL.
# First run: installs uv and a private Python 3.13 environment (.venv) with the
# exact library versions the models were trained with (a few minutes).
# Later runs: starts in seconds.  Stop the app with Ctrl+C.
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo ">> Installing uv (Python package manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x .venv/bin/python ]; then
  echo ">> Creating Python 3.13 environment..."
  uv venv --python 3.13 .venv
fi
echo ">> Checking libraries..."
uv pip install --quiet --python .venv/bin/python -r requirements.txt
echo
echo ">> App starting. Open  http://localhost:8501  in your Windows browser."
echo ">> Press Ctrl+C here to stop it."
echo
exec .venv/bin/python -m streamlit run src/ui/app.py
