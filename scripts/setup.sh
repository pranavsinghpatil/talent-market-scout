#!/usr/bin/env bash
# One-command local setup. Safe to re-run.
#
#   ./scripts/setup.sh
#
# Creates .venv, installs dependencies, writes a .env if there isn't one,
# then runs the test suite to prove the install works.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-python3}"

echo "==> Python"
"$PY" -c 'import sys; assert sys.version_info >= (3,10), f"need 3.10+, found {sys.version}"; print(sys.version)'

echo "==> Virtual environment (.venv)"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip

echo "==> Dependencies (this takes a few minutes the first time)"
python -m pip install --quiet -r requirements.txt

if [ ! -f .env ]; then
  echo "==> Writing .env (offline defaults, no API keys needed)"
  cp .env.example .env
  # Default to the offline stub so a fresh clone runs immediately.
  sed -i.bak 's|^LLM_MODEL=.*|LLM_MODEL=stub:offline|' .env
  sed -i.bak 's|^LLM_FALLBACK_MODEL=.*|LLM_FALLBACK_MODEL=stub:offline|' .env
  rm -f .env.bak
else
  echo "==> .env already exists, leaving it alone"
fi

echo "==> Tests"
python -m pytest -q

cat <<'EOF'

Setup complete.

  source .venv/bin/activate
  python cli.py "Data Analyst, Bangalore"     # clear request, no pause
  python cli.py "Engineer, Texas"             # pauses and asks you questions
  streamlit run ui/streamlit_app.py           # web UI

To use real data, edit .env:
  LLM_MODEL=google_genai:gemini-2.0-flash   + GOOGLE_API_KEY
  JOBS_PROVIDER=adzuna                      + ADZUNA_APP_ID / ADZUNA_APP_KEY
EOF
