#!/usr/bin/env bash
# Build/install into the active Hypertor Poetry environment (or PYTHON override).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BINDING="$ROOT/data/darkflow/python"
if [[ ! -f "$BINDING/Cargo.toml" ]]; then
    echo "Missing DarkFlow Python binding: initialize and patch data/darkflow first." >&2
    exit 1
fi
if [[ -n "${PYTHON:-}" ]]; then
    PY=("$PYTHON")
elif command -v poetry >/dev/null 2>&1; then
    cd "$ROOT"
    PY=("$(poetry run python -c 'import sys; print(sys.executable)')")
else
    PY=(python3)
fi
# Run from the submodule so its rust-toolchain.toml is respected.
cd "$BINDING"
"${PY[@]}" -m pip install --no-deps --force-reinstall .
"${PY[@]}" -c 'import darkflow_native as d; assert d.API_VERSION == 1 and len(d.FEATURE_NAMES) == 15; print("darkflow_native:", d.__file__, d.FEATURE_NAMES)'
