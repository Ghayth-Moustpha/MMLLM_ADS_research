# Sourced by the other scripts (after `cd` to the repo root): pick the Python interpreter.
# uv project env if uv exists, else the .venv created by setup_env.sh, else system python3.
if command -v uv >/dev/null 2>&1; then PY=(uv run python)
elif [ -x .venv/bin/python ]; then PY=(.venv/bin/python)
else PY=(python3); fi
