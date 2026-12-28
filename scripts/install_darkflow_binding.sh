#!/usr/bin/env bash
# Build/install DarkFlow into the selected Python environment.
# Priority: PYTHON > active virtualenv/conda/pyenv > Poetry > system Python.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Resolve the DarkFlow checkout. DARKFLOW_ROOT is an explicit override;
# otherwise prefer the declared Git submodule location, then common siblings.
DARKFLOW_ROOT_OVERRIDE="${DARKFLOW_ROOT:-}"
if [[ -n "$DARKFLOW_ROOT_OVERRIDE" ]]; then
    candidates=("$DARKFLOW_ROOT_OVERRIDE")
else
    candidates=(
        "$ROOT/data/darkflow"
        "$ROOT/data/exps/DarkFlow"
        "$ROOT/data/exps/darkflow"
        "$ROOT/../darkflow"
        "$ROOT/../DarkFlow"
    )
fi

DARKFLOW_ROOT=""
for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate/python/Cargo.toml" && \
          -f "$candidate/python/pyproject.toml" ]]; then
        DARKFLOW_ROOT="$(cd -- "$candidate" && pwd)"
        break
    fi
done

if [[ -z "$DARKFLOW_ROOT" ]]; then
    echo "DarkFlow Python binding source not found." >&2
    if [[ -n "$DARKFLOW_ROOT_OVERRIDE" ]]; then
        echo "DARKFLOW_ROOT must point to the DarkFlow repository root." >&2
    else
        echo "Initialize the data/darkflow submodule or set DARKFLOW_ROOT." >&2
    fi
    exit 2
fi

BINDING="$DARKFLOW_ROOT/python"

# Select Python interpreter.
if [[ -n "${PYTHON:-}" ]]; then
    PY=("$PYTHON")
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PY=("$VIRTUAL_ENV/bin/python")
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    PY=("$CONDA_PREFIX/bin/python")
elif [[ -n "${PYENV_VIRTUAL_ENV:-}" || -n "${PYENV_VERSION:-}" ]] \
    && command -v pyenv >/dev/null 2>&1; then
    PY=("$(pyenv which python)")
elif command -v poetry >/dev/null 2>&1; then
    cd "$ROOT"
    PY=("$(poetry run python -c 'import sys; print(sys.executable)')")
else
    PY=(python3)
fi

# Display and validate the selected Python environment.
echo "[DarkFlow] Repository: $DARKFLOW_ROOT"
echo "[DarkFlow] Binding directory: $BINDING"
echo "[DarkFlow] Python interpreter: ${PY[*]}"

"${PY[@]}" -c '
import sys

print("[DarkFlow] Python executable:", sys.executable)
print("[DarkFlow] Python version:", sys.version.split()[0])

if sys.implementation.name != "cpython" or sys.version_info < (3, 11):
    sys.exit("Error: DarkFlow requires CPython 3.11+")
'

# Always build/reinstall from the selected checkout. Do not skip merely
# because an older darkflow_native module happens to be importable.
# pyproject.toml declares maturin as the PEP 517 build backend.
cd "$BINDING"
echo "[DarkFlow] Building and installing Python binding..."
"${PY[@]}" -m pip install --no-cache-dir --no-deps --force-reinstall .

# Verify the extension installed into the same interpreter selected above.
cd "$ROOT"
"${PY[@]}" -c '
import darkflow_native as d

assert len(d.FEATURE_NAMES) == 15, "Unexpected feature count"
print("[DarkFlow] Module:", d.__file__)
print("[DarkFlow] Packet API:", d.API_VERSION)
print("[DarkFlow] Flow API:", d.FLOW_API_VERSION)
print("[DarkFlow] Features:", d.FEATURE_NAMES)
print("[DarkFlow] Installation successful.")
'
