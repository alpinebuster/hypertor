# %%
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import functools
import os
import glob
import ipaddress
import itertools
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

import hypertor.aug.tcp as tcp_aug
from hypertor.aug import convert_darkflow_features as darkflow


# %%
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}][PID {os.getpid()}] {msg}", flush=True)


def normalize_flow_key(src_ip, src_port, dst_ip, dst_port):
    ip1 = int(ipaddress.ip_address(src_ip))
    ip2 = int(ipaddress.ip_address(dst_ip))

    p1 = int(src_port)
    p2 = int(dst_port)

    if (ip1, p1) <= (ip2, p2):
        return f"{ip1}:{p1}-{ip2}:{p2}"
    else:
        return f"{ip2}:{p2}-{ip1}:{p1}"


# %%
def _build(
    simulator: "tcp_aug.TCPSequenceSimulator",
    related_df: pd.DataFrame,
    all_cols,
    target_len,
):
    cols_numeric = ["tcp_window_seq", "pkt_len_seq"]
    cols_large = ["ttl_seq", "pkt_usec_seq"]
    F = len(related_df)

    X_aug_list = []
    for i in range(F):
        feature_list = []

        for col in all_cols:
            seq_col = darkflow.parse_list_column(related_df.iloc[i][col])
            feature_list.append(seq_col)

        if len(feature_list[0]) >= 3:
            # shape = [C, T_var]
            seq = np.stack(feature_list, axis=0)
            if seq.shape[1] > target_len:
                seq = seq[:, :target_len]
            seq_aug = simulator.augment_tcp_sequence(seq)
            X_aug_list.append(seq_aug)

    if len(X_aug_list) > 0:
        X_aug = np.stack(X_aug_list, axis=0)  # [F, C, target_len]

        # Normalization
        #   1) cols_small -> remains unchanged
        #   2) cols_numeric -> min-max
        #   3) cols_large -> log + min-max
        idx_numeric = [all_cols.index(c) for c in cols_numeric]
        X_aug[:, idx_numeric, :] = darkflow.min_max_normalize_np(
            X_aug[:, idx_numeric, :]
        )

        idx_large = [all_cols.index(c) for c in cols_large]
        X_aug[:, idx_large, :] = darkflow.log_min_max_normalize_np(
            X_aug[:, idx_large, :]
        )

        # Apply direction to other per-packet features
        dir_idx = all_cols.index("pkt_dir_seq")
        # shape: [C, T]
        direction = X_aug[:, dir_idx, :]
        for j, col in enumerate(all_cols):
            if col == "pkt_dir_seq":
                continue
            X_aug[:, j, :] = X_aug[:, j, :] * direction

        return X_aug  # [F, C, T]
    else:
        return None


def _find_related_flows(
    aug_config: "tcp_aug.TCPAugmentationConfig",
    fp_df,
    row,
):
    base_df = pd.DataFrame([row._asdict()])

    def _attach_and_trim(candidate_df):
        candidate_df = candidate_df[candidate_df["norm_flow_key"] != row.norm_flow_key]
        _combined = pd.concat([base_df, candidate_df])
        _combined = _combined.drop_duplicates()
        _combined = _combined.head(aug_config.num_newold_flows)
        return _combined.reset_index(drop=True)

    level1 = fp_df[
        (fp_df["tcp_client_fp"] == row.tcp_client_fp)
        & (fp_df["tls_client_fp"] == row.tls_client_fp)
        & (fp_df["path_client_fp"] == row.path_client_fp)
    ]
    if len(level1) >= aug_config.num_newold_flows:
        return _attach_and_trim(level1)

    level2 = fp_df[
        (fp_df["tcp_client_fp"] == row.tcp_client_fp)
        & (fp_df["tls_client_fp_1"] == row.tls_client_fp_1)
        & (fp_df["tls_client_fp_3"] == row.tls_client_fp_3)
        & (fp_df["path_client_fp_2"] == row.path_client_fp_2)
    ].copy()

    if len(level2) > 0:
        if pd.isna(row.path_client_fp_1):
            level2["path_client_fp_1_diff"] = 1e9
        else:
            level2["path_client_fp_1_diff"] = (
                (
                    pd.to_numeric(level2["path_client_fp_1"], errors="coerce")
                    - row.path_client_fp_1
                )
                .abs()
                .fillna(1e9)
            )
        level2 = level2.sort_values("path_client_fp_1_diff")

    if len(level2) >= aug_config.num_newold_flows:
        return _attach_and_trim(level2)

    level3 = fp_df[
        (fp_df["tcp_client_fp"] == row.tcp_client_fp)
        & (fp_df["tls_client_fp_1"] == row.tls_client_fp_1)
        & (fp_df["tls_client_fp_3"] == row.tls_client_fp_3)
    ].copy()

    if len(level3) > 0:
        if pd.isna(row.path_client_fp_2):
            level3["path_client_fp_2_match"] = False
        else:
            level3["path_client_fp_2_match"] = (
                level3["path_client_fp_2"] == row.path_client_fp_2
            )

        if pd.isna(row.path_client_fp_1):
            level3["path_client_fp_1_diff"] = 1e9
        else:
            level3["path_client_fp_1_diff"] = (
                (
                    pd.to_numeric(level3["path_client_fp_1"], errors="coerce")
                    - row.path_client_fp_1
                )
                .abs()
                .fillna(1e9)
            )

        level3 = level3.sort_values(
            by=["path_client_fp_2_match", "path_client_fp_1_diff"],
            ascending=[False, True],
        )

    if len(level3) >= aug_config.num_newold_flows:
        return _attach_and_trim(level3)

    level4 = fp_df[
        (fp_df["tcp_client_fp"] == row.tcp_client_fp)
        & (
            (fp_df["tls_client_fp_1"] == row.tls_client_fp_1)
            | (fp_df["tls_client_fp_3"] == row.tls_client_fp_3)
        )
    ].copy()

    if len(level4) > 0:
        if pd.isna(row.path_client_fp_1):
            level4["path_client_fp_1_diff"] = 1e9
        else:
            level4["path_client_fp_1_diff"] = (
                (
                    pd.to_numeric(level4["path_client_fp_1"], errors="coerce")
                    - row.path_client_fp_1
                )
                .abs()
                .fillna(1e9)
            )
        level4 = level4.sort_values("path_client_fp_1_diff")

    if len(level4) >= aug_config.num_newold_flows:
        return _attach_and_trim(level4)

    combined = pd.concat([base_df, level4])
    combined = combined.drop_duplicates()

    # Padding
    pad_count = aug_config.num_newold_flows - len(combined)
    if pad_count > 0:
        pad_df = pd.DataFrame([row._asdict()] * pad_count)
        combined = pd.concat([combined, pad_df])
    return combined.head(aug_config.num_newold_flows).reset_index(drop=True)


def build_flows(
    simulator: "tcp_aug.TCPSequenceSimulator",
    row,
    fp_df,
    all_cols,
    aug_config: "tcp_aug.TCPAugmentationConfig",
):
    if aug_config.num_newold_flows > 1:
        related_df = _find_related_flows(aug_config, fp_df, row)
    else:
        related_df = pd.DataFrame([row])  # To DataFrame

    X = _build(
        simulator,
        related_df,
        all_cols,
        aug_config.target_seq_len,
    )  # [F, C, T]

    if X is not None:
        F = aug_config.num_newold_flows
        if X.shape[0] < F:
            pad = np.zeros(
                (F - X.shape[0], X.shape[1], X.shape[2]),
                dtype=np.float32,
            )
            X = np.concatenate([X, pad], axis=0)
        if X.shape[0] > F:
            X = X[:F]

    return X  # [F, C, T]


def build_dataset(
    simulator: "tcp_aug.TCPSequenceSimulator",
    df,
    fp_df,
    all_cols,
    aug_config: "tcp_aug.TCPAugmentationConfig",
):
    classes: list = sorted(df.label.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    log(f"class_to_idx: {class_to_idx}")

    # [all_classes, samples_per_class, F, C, T]
    all_data: list[list] = [[] for _ in classes]
    for i, row in enumerate(df.itertuples(index=False), 1):
        log(f"[{i}/{len(df)}] label={row.label}, flow_key={row.flow_key}")
        label = row.label
        cls_idx = class_to_idx[label]

        # X shape = [F, C, T]
        X = build_flows(simulator, row, fp_df, all_cols, aug_config)
        # log(f"X: {X.shape}")
        if X is not None:
            all_data[cls_idx].append(X)

    F = aug_config.num_newold_flows
    C = len(all_cols)
    T = aug_config.target_seq_len

    all_data_np = [  # shape = [num_class, num_samples, F, C, T]
        np.stack(class_samples, axis=0)  # shape = [num_samples, F, C, T]
        for class_samples in all_data
    ]
    min_samples = min(d.shape[0] for d in all_data_np)
    max_samples = max(d.shape[0] for d in all_data_np)
    dataset = np.zeros((len(classes), min_samples, F, C, T), dtype=np.float32)
    dataset_max = np.zeros((len(classes), max_samples, F, C, T), dtype=np.float32)

    class_counts = {}
    for cls_idx, d in enumerate(all_data_np):
        log(f"class {classes[cls_idx]}(id {cls_idx}): {d.shape[0]} samples")
        dataset[cls_idx] = d[:min_samples]
        dataset_max[cls_idx, : d.shape[0]] = d
        class_counts[classes[cls_idx]] = d.shape[0]

    return dataset, (dataset_max, class_counts)


def csv2numpy(
    aug_config: "tcp_aug.TCPAugmentationConfig",
    dataset: str = "sc",
    ratio: float = 0.00001,
):
    if dataset.lower() == "sc":
        base_path = "../../data/sc/csv"
        lpbase_path = "../../data/lpsc/csv"
    else:
        raise RuntimeError("Wrong dataset")

    base_file = os.path.join(base_path, "darkflow_raw_tls_client_fp-cleaned.csv")
    # The cicdarknet dataset did NOT support multi flows
    if dataset.lower() == "cicdarknet" or ratio == 1.0:
        base_file = os.path.join(base_path, "darkflow_raw.csv")
    fpbase_file = os.path.join(lpbase_path, f"darkflow_raw_{ratio}.csv")

    df = pd.read_csv(base_file, encoding="utf-8-sig")
    log(f"raw: {df['label'].value_counts()}")

    if ratio == 1.0:
        fp_df = None
    else:
        fp_df = pd.read_csv(fpbase_file, encoding="utf-8-sig")

        fp_df[["tls_client_fp_1", "tls_client_fp_2", "tls_client_fp_3"]] = fp_df[
            "tls_client_fp"
        ].str.split("_", expand=True)
        for c in ["tls_client_fp_1", "tls_client_fp_2", "tls_client_fp_3"]:
            fp_df[c] = fp_df[c].fillna("").astype(str)

        fp_df[["path_client_fp_1", "path_client_fp_2"]] = fp_df[
            "path_client_fp"
        ].str.split("_", expand=True)
        fp_df["path_client_fp_1"] = pd.to_numeric(
            fp_df["path_client_fp_1"], errors="coerce"
        ).astype("Int64")
        fp_df["path_client_fp_2"] = pd.to_numeric(
            fp_df["path_client_fp_2"], errors="coerce"
        ).astype("Int64")

        intersect_df = df.merge(
            fp_df[["norm_flow_key"]],
            on="norm_flow_key",
            how="inner",
        )
        label_count = intersect_df["label"].value_counts(dropna=False)
        log(f"intersect label count:\n{label_count}")
        # import pdb;pdb.set_trace()

    df[["tls_client_fp_1", "tls_client_fp_2", "tls_client_fp_3"]] = df[
        "tls_client_fp"
    ].str.split("_", expand=True)
    for c in ["tls_client_fp_1", "tls_client_fp_2", "tls_client_fp_3"]:
        df[c] = df[c].fillna("").astype(str)

    df[["path_client_fp_1", "path_client_fp_2"]] = df["path_client_fp"].str.split(
        "_", expand=True
    )
    df["path_client_fp_1"] = pd.to_numeric(
        df["path_client_fp_1"], errors="coerce"
    ).astype("Int64")
    df["path_client_fp_2"] = pd.to_numeric(
        df["path_client_fp_2"], errors="coerce"
    ).astype("Int64")

    simulator = tcp_aug.TCPSequenceSimulator(aug_config)
    all_cols = [
        "pkt_dir_seq",
        "pkt_len_seq",
        "pkt_usec_seq",
        "tcp_window_seq",
        "fin_seq",
        "syn_seq",
        "rst_seq",
        "psh_seq",
        "ack_seq",
        "urg_seq",
        "cwr_seq",
        "ece_seq",
        "ttl_seq",
        "ip_df_seq",
        "ip_mf_seq",
    ]

    # [all_classes, all_samples, F, C, T]
    dataset_5d, (dataset_max_5d, class_counts) = build_dataset(
        simulator, df, fp_df, all_cols, aug_config
    )
    log(f"{dataset_5d.shape}")
    log(f"{dataset_max_5d.shape}")
    return dataset_5d, (dataset_max_5d, class_counts)


def get_sim_name(cfg: "tcp_aug.TCPAugmentationConfig") -> str:
    sim_flags = {
        "nagle": cfg.simulate_nagle,
        "shift": cfg.simulate_packet_shift,
        "loss": cfg.simulate_packet_loss,
        "dup": cfg.simulate_packet_duplication,
    }

    enabled = [name for name, flag in sim_flags.items() if flag]

    if len(enabled) == 0:
        return "none"
    elif len(enabled) == 1:
        return enabled[0]
    else:
        return "all"


def build_sim_flags(sim_name: str):
    return {
        "simulate_nagle": sim_name in ["nagle", "all"],
        "simulate_packet_shift": sim_name in ["shift", "all"],
        "simulate_packet_loss": sim_name in ["loss", "all"],
        "simulate_packet_duplication": False,  # Already done in nagle
    }


# %% [markdown]
#
# 1) Single Flow
#    * Len 30 -> raw, aug(nagle, shift, loss, all)
#    * Len 60 -> raw, aug(nagle, shift, loss, all)
#    * Len 90 -> raw, aug(nagle, shift, loss, all)
# 2) 3 Flow
#    ...
# 3) 6 Flow
#    ...
# 4) 9 Flow
#    ...


# %% [markdown]
# SC


# %%
def _exp_sc_darknet(aug_config: "tcp_aug.TCPAugmentationConfig", ratio):
    # csv -> pd -> numpy[all_classes, all_samples, F, C, T]
    sc_dataset_5d, (sc_dataset_max_5d, sc_class_counts) = csv2numpy(
        aug_config, "sc", ratio
    )

    if ratio == 1.0:
        _cache_subpath = "cache"
    else:
        _cache_subpath = f"cache_max_rate_{aug_config.max_rate}"
    sc_cache_path = os.path.join(
        HYPERTOR_DATA_PATH,
        "sc",
        _cache_subpath,
        f"ratio_{ratio}",
    )
    if not os.path.exists(sc_cache_path):
        os.makedirs(sc_cache_path, exist_ok=True)
    sim_name = get_sim_name(aug_config)

    file_name = (
        f"sc_flows{aug_config.num_newold_flows}"
        f"_sim{sim_name}"
        f"_len{aug_config.target_seq_len}"
        f"_seed{aug_config.seed}_5d.npy"
    )
    np.save(
        os.path.join(sc_cache_path, file_name),
        sc_dataset_5d,
    )

    file_name_max = (
        f"sc_flows{aug_config.num_newold_flows}"
        f"_sim{sim_name}"
        f"_len{aug_config.target_seq_len}"
        f"_seed{aug_config.seed}_max_5d.npy"
    )
    np.save(
        os.path.join(sc_cache_path, file_name_max),
        sc_dataset_max_5d,
    )


# flows: [1], sim: [none, nagle, shift, loss, all], seq_len: [30, 60, 90]
def run_sc_exp(num_flows, sim_name, seq_len, ratio, maxrate, seed=2026):
    sim_flags = build_sim_flags(sim_name)

    sc_aug_config = tcp_aug.TCPAugmentationConfig(
        **sim_flags,
        target_seq_len=seq_len,
        drop_seq_len=5,
        num_newold_flows=num_flows,
        seed=seed,
        max_rate=maxrate,
    )

    log(
        f"Running sc exp: ratio={ratio}, flows={num_flows}, sim={sim_name}, len={seq_len}, maxrate={maxrate}, seed={seed}"
    )
    _exp_sc_darknet(sc_aug_config, ratio)


def exp_sc_flows(ratio, maxrate, seed=2026):
    if ratio == 1.0:
        flows = [1]
    else:
        flows = [1, 3, 6, 9]
    sims = ["none", "nagle", "shift", "loss", "all"]
    seq_lens = [30, 60, 90]

    run_sc_exp_partial = functools.partial(
        run_sc_exp,
        ratio=ratio,
        seed=seed,
        maxrate=maxrate,
    )
    for f, s, l in itertools.product(flows, sims, seq_lens):
        run_sc_exp_partial(f, s, l)


# %%
def parse_args():
    parser = argparse.ArgumentParser(description="Experiment Config")
    parser.add_argument(
        "--dataset", type=str, default="all", help="Dataset name (e.g., sc)"
    )
    parser.add_argument(
        "--maxrate", type=float, default=0.165, help="Max sim rate (e.g., 0.165, 0.365)"
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.00001,
        help="Dataset ratio (e.g., 1, 0.001 and 0.00001)",
    )
    parser.add_argument(
        "--seed", type=str, default="2015-2026", help="Random seed (2015, 2015-2026)"
    )
    return parser.parse_args()


def parse_seed(seed_str: str):
    """
    1) 2020
    2) 2015-2026
    """
    if "-" in seed_str:
        _start, _end = seed_str.split("-")
        start, end = int(_start), int(_end)
        return list(range(start, end + 1))  # Including end
    else:
        return [int(seed_str)]


def run_experiment(dataset, ratio, maxrate, seed):
    log(f"\nDataset: {dataset}, Ratio: {ratio}, Seed: {seed}")

    if dataset.lower() == "sc":
        exp_sc_flows(ratio, maxrate, seed)
    else:
        raise RuntimeError("Wrong dataset!")


# %%
if __name__ == "__main__":
    args = parse_args()
    DATASET: str = args.dataset
    RATIO: float = args.ratio
    MAXRATE: float = args.maxrate
    SEEDS = parse_seed(args.seed)
    cpus = os.cpu_count() or 1
    log(f"Total {cpus} CPUs")
    log(f"Dataset: {DATASET}, Ratio: {RATIO}, Seeds: {SEEDS}, MAXRATE: {MAXRATE}")

    current_file = Path(__file__).resolve()
    current_dir = current_file.parent
    HYPERTOR_DATA_PATH = (current_dir / "../../data").resolve()
    log(f"current_file: {current_file}")
    log(f"current_dir: {current_dir}")
    log(f"HYPERTOR_DATA_PATH: {HYPERTOR_DATA_PATH}")

    # If `max_workers` is not specified, it defaults to the number of CPU cores
    tasks = []
    if DATASET.lower() == "all":
        datasets = ["sc"]
    else:
        datasets = [DATASET]
    for seed in SEEDS:
        for ds in datasets:
            tasks.append((ds, RATIO, MAXRATE, seed))

    with ProcessPoolExecutor(max_workers=min(len(tasks), cpus - 1)) as executor:
        futures = [
            executor.submit(run_experiment, ds, ratio, maxrate, seed)
            for ds, ratio, maxrate, seed in tasks
        ]

        for future in futures:
            future.result()
