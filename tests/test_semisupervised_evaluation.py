import ast
from pathlib import Path


def test_evaluation_paths_do_not_consume_unlabeled_auxiliary_flows():
    root = Path(__file__).resolve().parents[1]
    sources = [root / "hypertor/core/evaluation_lib.py"]
    metarocketc = root / "data/exps/MetaRockETC"
    if metarocketc.exists():
        sources.extend(metarocketc.rglob("*.py"))

    for path in sources:
        if not path.exists() or path.suffix != ".py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(token in node.name.lower() for token in ("eval", "test", "predict")):
                continue
            names = {
                item.id.lower()
                for item in ast.walk(node)
                if isinstance(item, ast.Name)
            }
            assert not any(
                "unlabel" in name or "auxiliary_flow" in name or name in {"u_samples", "u_data"}
                for name in names
            ), f"unlabeled auxiliary flow leaked into {path}:{node.name}"
