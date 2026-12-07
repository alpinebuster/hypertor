import json
import time

from types import SimpleNamespace

import numpy as np
import pandas as pd

from fp_multi_flows import _find_related_flows


def make_mock_dataframe(
    num_rows: int,
    seed: int = 2026,
    prefix: str = "flow",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tcp_fp = rng.integers(0, 20, num_rows)
    tls_fp_1 = rng.integers(0, 5, num_rows)
    tls_fp_2 = rng.integers(0, 3, num_rows)
    tls_fp_3 = rng.integers(0, 5, num_rows)

    path_fp_1 = rng.integers(0, 30, num_rows)
    path_fp_2 = rng.integers(0, 5, num_rows)

    df = pd.DataFrame(
        {
            "norm_flow_key": [f"{prefix}_{i}" for i in range(num_rows)],
            "tcp_client_fp": tcp_fp.astype(str),
            "tls_client_fp_1": tls_fp_1.astype(str),
            "tls_client_fp_2": tls_fp_2.astype(str),
            "tls_client_fp_3": tls_fp_3.astype(str),
            "path_client_fp_1": path_fp_1,
            "path_client_fp_2": path_fp_2,
        }
    )
    df["tls_client_fp"] = (
        df["tls_client_fp_1"]
        + "_"
        + df["tls_client_fp_2"]
        + "_"
        + df["tls_client_fp_3"]
    )
    df["path_client_fp"] = (
        df["path_client_fp_1"].astype(str) + "_" + df["path_client_fp_2"].astype(str)
    )

    return df


def benchmark_retrieval(
    num_flows: int,
    fp_df: pd.DataFrame,
    anchor_df: pd.DataFrame,
    num_classes: int = 6,
    num_shots: int = 10,
    num_queries: int = 15,
    num_episodes: int = 100,
    warmup_episodes: int = 10,
    support_only: bool = False,
    seed: int = 2026,
):
    rng = np.random.default_rng(seed)
    aug_config = SimpleNamespace(
        num_flows=num_flows,
    )
    num_anchors = num_classes * (num_shots if support_only else num_shots + num_queries)
    rows = list(anchor_df.itertuples(index=False))
    episode_times = []
    for episode in range(warmup_episodes + num_episodes):
        indices = rng.choice(
            len(rows),
            size=num_anchors,
            replace=False,
        )

        episode_rows = [rows[i] for i in indices]
        # Single-flow does not perform auxiliary retrieval.
        if num_flows == 1:
            elapsed_ms = 0.0
        else:
            start = time.perf_counter()
            for row in episode_rows:
                related_df = _find_related_flows(
                    aug_config,
                    fp_df,
                    row,
                )
            elapsed_ms = (time.perf_counter() - start) * 1000

        if episode >= warmup_episodes:
            episode_times.append(elapsed_ms)

    return {
        "num_flows": num_flows,
        "pool_size": len(fp_df),
        "num_anchors": num_anchors,
        "retrieval_ms": float(np.mean(episode_times)),
        "retrieval_std_ms": float(np.std(episode_times)),
        "retrieval_p95_ms": float(np.percentile(episode_times, 95)),
        "retrieval_per_anchor_ms": float(np.mean(episode_times) / num_anchors),
    }


if __name__ == "__main__":
    """python benchmark_retrieval.py"""
    fp_df = make_mock_dataframe(
        num_rows=10000,
        seed=2026,
        prefix="candidate",
    )
    anchor_df = make_mock_dataframe(
        num_rows=2000,
        seed=2025,
        prefix="anchor",
    )

    all_results = {}
    for num_flows in [1, 3, 6, 9]:
        result = benchmark_retrieval(
            num_flows=num_flows,
            fp_df=fp_df,
            anchor_df=anchor_df,
            num_classes=6,
            num_shots=10,
            num_queries=15,
            num_episodes=100,
            warmup_episodes=10,
        )
        all_results[str(num_flows)] = result
        print(json.dumps(result, indent=4))
    with open("retrieval_cost.json", "w") as f:
        json.dump(all_results, f, indent=4)
