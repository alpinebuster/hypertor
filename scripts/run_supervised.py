#!/usr/bin/env python3
"""Native full-supervision validation, separate from the paper's few-shot runs.

Run preparation with HyperTor's environment. Mamba models use their named
pyenv environments and vendored original fine-tune.py; --model-python overrides
the training interpreter. Dataset names select PCAP roots under data/_traces/_raw
unless --data-pcap-dir is provided.
"""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_experiments import DATASETS, DATA_PATHS, pyenv_python
from hypertor.core.run_directories import claim_run_directory, resolve_output_dir
from hypertor.core.experiment_artifacts import (
    finish_experiment,
    start_experiment,
    update_experiment_data,
    update_run_metadata,
    write_commands_file,
)

METHODS = {"lexnet": "LEXNet", "netmamba": "NetMamba", "netmambaplus": "NetMambaPlus"}


def resolve_model_python(method, override=None):
    if override:
        # Preserve virtualenv symlinks; accept an executable name or a path.
        value = os.path.expanduser(override)
        return os.path.abspath(value) if os.path.sep in value else value
    if method in ("netmamba", "netmambaplus"):
        return pyenv_python(method)
    return sys.executable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--data-root", default=str(ROOT / "data"),
                   help="Directory containing _traces/; defaults to the project data directory")
    p.add_argument("--data-pcap-dir",
                   help="Override the dataset-specific PCAP directory under DATA_ROOT/_traces/_raw")
    p.add_argument("--cache-dir", default=str(ROOT / "data"))
    p.add_argument("--output-dir", required=True, help="Result root; each invocation creates runs/<run-id>")
    p.add_argument("--output-dir-exact", action="store_true", help="Use a fresh exact directory")
    p.add_argument("--model-python", help="Override the training interpreter; defaults to the named netmamba/netmambaplus pyenv virtualenv, or the current interpreter for LEXNet")
    p.add_argument("--checkpoint")
    p.add_argument("--label-map", default=str(ROOT / "label_map.json"))
    p.add_argument("--labels", help="Global class IDs; default is 0-7 or 0-3,5-7")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--data-seed", type=int, default=2026)
    p.add_argument("--train-fraction", type=float, default=.8)
    p.add_argument("--val-fraction", type=float, default=.1)
    p.add_argument("--idle-timeout", type=float, default=30)
    p.add_argument("--active-timeout", type=int, default=120)
    p.add_argument("--min-flow-packets", type=int, default=5)
    p.add_argument("--samples-per-label", type=int, default=0)
    p.add_argument("--seqlen", type=int, default=20)
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lda", action="store_true", help="NetMamba+ original label-distribution-aware fine-tuning")
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if not (0 < a.train_fraction < 1 and 0 < a.val_fraction < 1 and 16 <= a.seqlen <= a.packet_limit <= 1024 and 1 <= a.min_flow_packets <= a.seqlen):
        p.error("Invalid split, sequence length or eligibility threshold")
    if a.lda and a.method != "netmambaplus":
        p.error("--lda is a NetMamba+ option")
    if (a.epochs is not None and a.epochs < 1) or (a.batch_size is not None and a.batch_size < 1):
        p.error("Epochs and batch size must be positive")
    a.data_pcap_dir = str(Path(
        a.data_pcap_dir or Path(a.data_root) / "_traces" / "_raw" / DATA_PATHS[a.dataset]
    ).expanduser().resolve())
    if not Path(a.data_pcap_dir).is_dir():
        p.error(f"PCAP directory missing for {a.dataset}: {a.data_pcap_dir}; "
                "set --data-root or --data-pcap-dir")
    a.model_python = resolve_model_python(a.method, a.model_python)
    if (not a.prepare_only or a.method == "lexnet") and shutil.which(a.model_python) is None:
        p.error(f"Training interpreter not found or not executable: {a.model_python}; "
                "configure the named pyenv environment or pass --model-python")
    output = resolve_output_dir(a.output_dir, exact=a.output_dir_exact)
    claim_run_directory(output, marker=".supervised-started")
    a.output_dir = str(output)
    print(f"[RUN DIRECTORY] {output}", flush=True)
    model_root = ROOT / "data/exps" / METHODS[a.method]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(model_root), str(model_root / "src"), os.environ.get("PYTHONPATH", "")]))
    labels = a.labels or ("0-7" if a.dataset in ("cicdarknet", "tcub") else "0-3,5-7")
    write_commands_file(output)
    if a.method != "lexnet":
        start_experiment(
            output,
            method=METHODS[a.method],
            dataset=a.dataset,
            config=vars(a),
            model_input=(
                {
                    "feature_names": ["native_packet_bytes"],
                    "representation": "native_5_packet_prefix_bytes",
                    "layout": "NCHW",
                    "shape_per_flow": [1, 40, 40],
                    "byte_length": 1600,
                    "byte_backend": "darkflow",
                }
                if a.method == "netmamba"
                else {
                    "feature_names": [
                        "native_packet_bytes",
                        "signed_packet_size_sequence",
                        "packet_inter_arrival_time_sequence",
                    ],
                    "representation": "fused3_multimodal_byte_size_iat",
                    "byte_length": 1600,
                    "sequence_length": a.seqlen,
                }
            ),
        )
    common = ["--dataset", a.dataset, "--data-pcap-dir", a.data_pcap_dir,
              "--cache-dir", str(Path(a.cache_dir).resolve()), "--label-map", str(Path(a.label_map).resolve()) if a.label_map else "",
              "--split-seed", str(a.split_seed), "--data-seed", str(a.data_seed),
              "--train-fraction", str(a.train_fraction), "--idle-timeout", str(a.idle_timeout),
              "--active-timeout", str(a.active_timeout), "--min-flow-packets", str(a.min_flow_packets),
              "--samples-per-label", str(a.samples_per_label), "--packet-limit", str(a.packet_limit)]
    if a.method == "lexnet":
        cmd = [a.model_python, str(model_root / "lexnet_tor.py"), *common,
               "--supervised", "--train-labels", labels, "--test-labels", labels,
               "--val-fraction", str(a.val_fraction), "--seqlen", str(a.seqlen),
               "--seed", str(a.seed), "--source-epochs", str(a.epochs or 1000),
               "--source-batch-size", str(a.batch_size or 1024), "--batch-log-every", "0",
               "--device", a.device, "--output-dir", str(output), "--output-dir-exact"]
        if a.prepare_only:
            cmd.append("--prepare-only")
        subprocess.run(cmd, cwd=model_root, env=env, check=True)
        if (output / "run_metadata.json").is_file():
            update_run_metadata(
                output,
                driver="scripts/run_supervised.py",
                driver_command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                driver_config=vars(a),
            )
        return
    # Verify the actual weights before costly extraction; ZIPs often contain LFS pointers.
    ck = Path(a.checkpoint or model_root / ("pre-train.pth" if a.method == "netmamba" else "fuse3_mamba_pretrain.pth")).resolve()
    if not a.prepare_only:
        if not ck.is_file():
            p.error(f"Missing checkpoint: {ck}")
        with ck.open("rb") as f:
            if f.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                p.error(f"Checkpoint is a Git LFS pointer: {ck}; run git lfs pull")
    import numpy as np
    from hypertor.core.supervised_data import export_native_splits
    sys.path.insert(0, str(model_root))
    fingerprint = None
    if a.method == "netmamba":
        import netmamba_byte_tor as adapter
        opts = adapter.parser().parse_args([*common, "--labels", labels, "--hypertor-root", str(ROOT), "--capacity-val-fraction", str(a.val_fraction)])
        opts.supervised = True
        tr, te, fingerprint, source_metadata = adapter.prepare_data(opts)
        selected = sorted(tr)
        def pack(data, split):
            return {"bytes": np.concatenate([data[c] for c in selected]),
                    "labels": np.concatenate([np.full(len(data[c]), c, dtype=np.int64) for c in selected]),
                    "ids": np.asarray([fid for c in selected for fid in source_metadata["split_manifest"][split][str(c)]])}
        outer, test = pack(tr, "train"), pack(te, "test")
        representation = "bytes"
    else:
        import prepare_netmambaplus_tor as prep
        import netmambaplus_tor as adapter
        opts = prep.parser().parse_args([*common, "--hypertor-root", str(ROOT), "--seqlen", str(a.seqlen)])
        opts.supervised = True
        selected = adapter.parse_labels(labels)
        data = []
        source_metadata = {}
        for pool in ("train", "test"):
            opts.pool = pool
            cache_path = Path(prep.prepare(opts)).expanduser().resolve()
            parsed = adapter.load_data(cache_path, pool=pool, expected_seqlen=a.seqlen)
            pool_metadata = parsed["meta"]
            source_metadata[pool] = {
                **adapter.compact_cache_metadata(pool_metadata),
                "cache_path": str(cache_path),
            }
            mask = np.isin(parsed["labels"], selected)
            data.append({k: parsed[k][mask] for k in ("bytes", "sizes", "intervals", "labels", "ids")})
        outer, test = data
        representation = "multimodal"
    prepared = output / "native_data"
    native_manifest = export_native_splits(
        prepared, outer, test, selected, a.val_fraction, a.split_seed, representation
    )
    update_experiment_data(
        output,
        {
            "pcap_root": a.data_pcap_dir,
            "cache_dir": str(Path(a.cache_dir).resolve()),
            "native_data_dir": str(prepared.resolve()),
            "representation": representation,
            "cache_metadata": source_metadata,
            "cache_fingerprint": fingerprint,
            "global_labels": sorted(int(c) for c in selected),
            "split": {
                "protocol": "full_supervised_validation_selected",
                "train_fraction": a.train_fraction,
                "validation_fraction": a.val_fraction,
                "split_seed": a.split_seed,
                "pools": {
                    name: {
                        "count": info["count"],
                        "class_counts": info["class_counts"],
                    }
                    for name, info in native_manifest["pools"].items()
                },
            },
        },
    )
    if a.prepare_only:
        finish_experiment(output, result_file=None, status="prepared")
        return
    model = "net_mamba_classifier" if a.method == "netmamba" else "fuse3_mamba_classifier"
    cmd = [a.model_python, str(model_root / "src/fine-tune.py"), "--data_path", str(prepared),
           "--model", model, "--finetune", str(ck), "--output_dir", str(output), "--log_dir", str(output),
           "--nb_classes", str(len(selected)), "--epochs", str(a.epochs or 120), "--blr", "0.002",
           "--num_workers", str(a.num_workers), "--seed", str(a.seed), "--device", a.device, "--no_amp"]
    if a.batch_size is not None or a.method == "netmambaplus":
        cmd += ["--batch_size", str(a.batch_size or 128)]
    if a.method == "netmambaplus":
        # Bi-flow extraction uses 10 x (80+80), not the uni-flow script's 5 x 320.
        cmd += ["--num_packet", "10", "--num_packet_byte", "160", "--stride_size", "4", "--seq_len", str(a.seqlen),
                "--dataset_type", "byte_size_interval", "--size_key", "signed_sizes"]
        if a.lda:
            cmd += ["--ldam", "--class_balance"]
    with ck.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()
    update_run_metadata(
        output,
        subprocess_command=cmd,
        checkpoint_path=str(ck),
        checkpoint_sha256=digest,
        global_labels=sorted(int(c) for c in selected),
        training_interpreter=a.model_python,
        model_root=str(model_root.resolve()),
    )
    subprocess.run(cmd, cwd=model_root, env=env, check=True)
    finish_experiment(output, result_file=None)


if __name__ == "__main__":
    """
    python scripts/run_supervised.py \
        --method netmamba \
        --dataset cicdarknet \
        --output-dir results/supervised/netmamba/cicdarknet

    python scripts/run_supervised.py \
        --method netmambaplus \
        --dataset cicdarknet \
        --output-dir results/supervised/netmambaplus/cicdarknet \
        --lda

    python scripts/run_supervised.py \
        --method lexnet \
        --dataset cicdarknet \
        --output-dir results/supervised/lexnet/cicdarknet
    """
    main()
