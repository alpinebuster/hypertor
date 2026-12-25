#!/usr/bin/env bash
# Build/install DarkFlow into the selected Python environment.
# Priority: PYTHON > active virtualenv/conda/pyenv > Poetry > system Python.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BINDING="$ROOT/data/darkflow/python"

if [[ ! -f "$BINDING/Cargo.toml" ]]; then
    echo "Missing DarkFlow Python binding: initialize and patch data/darkflow first." >&2
    exit 1
fi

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
echo "[DarkFlow] Binding directory: $BINDING"
echo "[DarkFlow] Python interpreter: ${PY[*]}"

"${PY[@]}" -c '
import sys

print("[DarkFlow] Python executable:", sys.executable)
print("[DarkFlow] Python version:", sys.version.split()[0])

if sys.implementation.name != "cpython" or sys.version_info < (3, 11):
    sys.exit("Error: DarkFlow requires CPython 3.11+")
'

# Run from the submodule so its rust-toolchain.toml is respected.
cd "$BINDING"
echo "[DarkFlow] Building and installing Python binding..."

"${PY[@]}" -m pip install --no-deps --force-reinstall .
# Verify the installed binding.
"${PY[@]}" -c '
import darkflow_native as d

assert d.API_VERSION == 1, "Unexpected packet API version"
assert d.FLOW_API_VERSION == 6, "Unexpected flow API version"
assert len(d.FEATURE_NAMES) == 15, "Unexpected feature count"

print("[DarkFlow] Module:", d.__file__)
print("[DarkFlow] Packet API:", d.API_VERSION)
print("[DarkFlow] Flow API:", d.FLOW_API_VERSION)
print("[DarkFlow] Features:", d.FEATURE_NAMES)
print("[DarkFlow] Installation successful.")
'
