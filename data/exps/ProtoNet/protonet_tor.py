"""EasyFSL ProtoNet for HyperTor PCAP episodes.
Uses EasyFSL's negative (unsquared) Euclidean distance. No inner-loop gradient updates.
"""

import argparse
import dataclasses
import json
import logging
import math
import random
import statistics
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_encoder(channels=64, norm="batch"):
    # Match the previous MAML convolutional feature extractor, without its linear head
    layers = []
    for i in range(3):
        if norm == "group":
            normalization = nn.GroupNorm(1, channels)
        else:
            normalization = nn.BatchNorm2d(
                channels, affine=True, track_running_stats=(norm == "running-batch")
            )
        layers += [
            nn.Conv2d(1 if i == 0 else channels, channels, 3, padding=1),
            normalization,
            nn.ReLU(),
            nn.MaxPool2d((1, 2), ceil_mode=True),
        ]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())


def build_model(channels=64, norm="batch"):
    from easyfsl.methods.prototypical_networks import PrototypicalNetworks

    return PrototypicalNetworks(
        backbone=build_encoder(channels, norm), use_softmax=False
    )


def clear_episode(net):
    # EasyFSL keeps these as plain tensor attributes. Release per-task graphs/state
    for name in ("prototypes", "support_features", "support_labels"):
        setattr(net, name, torch.empty(0))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak(device):
    return (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    )


def reset_peak(device):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def to_device(episode, device):
    return tuple(x.to(device) for x in episode)


def parse_labels(text):
    if text is None:
        return None

    result = []
    for part in text.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            result.extend(range(a, b + 1))
        else:
            result.append(int(part))

    if (
        not result
        or len(set(result)) != len(result)
        or not set(result) <= set(range(8))
    ):
        raise ValueError(f"Invalid class IDs: {result}")

    return result


def load_data(args, path, label_map, aug_enabled):
    from hypertor.core.common_ht import DatasetConfig
    from hypertor.core.train_lib import make_numpy_array
    from hypertor.aug.tcp.tor import TCPAugmentationConfig

    opts = dict(
        simulate_nagle=aug_enabled and args.nagle,
        simulate_packet_shift=aug_enabled and args.shift,
        simulate_packet_loss=aug_enabled and args.loss,
        simulate_packet_duplication=aug_enabled and args.duplication,
        target_seq_len=args.seq_len,
        drop_seq_len=args.drop_seq_len,
        num_newold_flows=1,
        simulation_seeds=tuple(args.simulation_seeds),
        simulation_samples_perclass=args.simulation_samples_perclass,
    )
    # Optional JSON fields can match non-default simulator settings from ours
    if args.tcp_config_json:
        extra = json.loads(Path(args.tcp_config_json).read_text())
        forbidden = set(opts) & set(extra)
        if forbidden:
            raise ValueError(f"Use CLI flags for {sorted(forbidden)}")
        opts.update(extra)

    cfg = DatasetConfig(
        dataset_name=args.dataset,
        pcap_path=str(path),
        cache_path=args.cache_dir,
        tcp_aug_config=TCPAugmentationConfig(**opts),
        balanced_batches=True,
        num_unlabeled_per_class=0,
        shuffle_labels_seed=args.shuffle_labels_seed,
        num_samples_per_label=args.samples_per_label,
        smooth_probability=0.0,
        negate_probability=0.0,
        pcap_options=dict(
            recursive=args.recursive,
            label_map=label_map,
            packet_limit=args.packet_limit,
            idle_timeout=args.idle_timeout,
            strict_labels=not args.skip_unknown_labels,
            deduplicate=not args.no_deduplicate,
            fingerprint=args.fingerprint,
            sampling_seed=args.pcap_sampling_seed,
        ),
    )
    data = make_numpy_array(
        cfg, batch_size=1, flows_shape=(args.height, args.seq_len)
    )  # includes the repository's label mapping

    return cfg, data


class Episodes:
    def __init__(self, cfg, data, labels, n_way, k, q, shape):
        from hypertor.core.datasets import TaskGenerator, AugmentationConfig

        self.n_way, self.k, self.q = n_way, k, q
        labels = sorted(data) if labels is None else labels
        if not 2 <= n_way <= len(labels) <= 8:
            raise ValueError(f"n_way={n_way}, selected classes={labels}")
        for c in labels:
            if c not in data:
                raise ValueError(f"Missing class {c}; available={sorted(data)}")
            if data[c].shape[1:] != (1, *shape):
                raise ValueError(f"Invalid class {c} shape: {data[c].shape}")
            if len(data[c]) < max(k, q):
                raise ValueError(f"Class {c}: {len(data[c])} samples; need {max(k, q)}")

        self.gen = TaskGenerator(
            dataclasses.replace(cfg, use_label_subset=labels),
            data,
            n_way,
            use_label_subset=labels,
        )
        self.aug = AugmentationConfig()  # TCP-Aug already applied by `pcap_cache.py`
        self.labels = labels

    def __call__(self):
        (xs, ys, _), (xq, yq, _) = self.gen.get_batches(
            [self.n_way * self.k, self.n_way * self.q], self.aug, [0, 0]
        )
        ys, yq = ys.long(), yq.long()
        for y, count in ((ys, self.k), (yq, self.q)):
            if y.ndim != 1 or not torch.equal(
                torch.bincount(y, minlength=self.n_way),
                torch.full((self.n_way,), count, dtype=torch.long),
            ):
                raise ValueError(
                    "TaskGenerator must return balanced episode-local labels 0..N-1"
                )

        return xs.float(), ys, xq.float(), yq


def meta_step(net, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    loss, acc = 0.0, 0.0
    # Same task-wise accumulation and number of episodes per update as MAML
    for xs, ys, xq, yq in zip(*batch):
        net.process_support_set(xs, ys)
        logits = net(xq)
        l = F.cross_entropy(logits, yq)
        (l / len(batch[0])).backward()
        loss = loss + l.detach() / len(batch[0])
        acc = acc + (logits.detach().argmax(-1) == yq).float().mean() / len(batch[0])
        clear_episode(net)

    optimizer.step()
    return loss, acc


def train(net, episodes, args, device):
    net.train()

    opt = torch.optim.Adam(net.parameters(), lr=args.meta_lr)
    reset_peak(device)
    t0 = time.perf_counter()
    for step in range(1, args.train_steps + 1):
        batch = tuple(
            torch.stack(z) for z in zip(*(episodes() for _ in range(args.task_num)))
        )
        batch = to_device(batch, device)
        loss, acc = meta_step(net, opt, batch)
        if step == 1 or step % args.log_every == 0 or step == args.train_steps:
            print(
                f"step={step} loss={loss.item():.5f} acc={acc.item() * 100:.2f}%",
                flush=True,
            )
        del batch, loss, acc

    sync(device)
    seconds = time.perf_counter() - t0
    mem = peak(device)
    opt.zero_grad(set_to_none=True)

    return seconds, mem


def evaluate(net, episodes, args, device):
    net.eval()  # With `--norm` batch, batch statistics are still used in evaluation
    sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    adapt_times, query_times, accs = [], [], []

    def one(measured):
        xs, ys, xq, yq = to_device(episodes(), device)
        sync(device)
        start = time.perf_counter()
        with torch.no_grad():
            net.process_support_set(xs, ys)

        sync(device)
        middle = time.perf_counter()
        with torch.no_grad():
            logits = net(xq)

        sync(device)
        end = time.perf_counter()
        if measured:
            adapt_times.append((middle - start) * 1000.0)
            query_times.append((end - middle) * 1000.0)
            accs.append((logits.argmax(-1) == yq).float().mean().item() * 100.0)

        clear_episode(net)

    for _ in range(args.warmup):
        one(False)

    seed_all(args.eval_seed)
    reset_peak(device)
    for _ in range(args.eval_episodes):
        one(True)

    sync(device)
    mem = peak(device)
    avg = statistics.mean(accs)
    std = statistics.stdev(accs) if len(accs) > 1 else 0.0

    return dict(
        accuracy_pct=avg,
        episode_accuracy_std_pct=std,
        episode_accuracy_ci95_approx_pct=1.96 * std / math.sqrt(len(accs)),
        adaptation_ms=statistics.mean(adapt_times),
        query_ms_per_episode=statistics.mean(query_times),
        adaptation_p50_ms=statistics.median(adapt_times),
        query_p50_ms=statistics.median(query_times),
        adaptation_p95_ms=float(np.percentile(adapt_times, 95)),
        query_p95_ms=float(np.percentile(query_times, 95)),
        eval_peak_memory_gb=mem,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument(
        "--dataset", choices=["cicdarknet", "tcub", "safesurf2025", "sc"], default="sc"
    )
    p.add_argument("--train-pcap-dir")
    p.add_argument("--test-pcap-dir")
    p.add_argument(
        "--allow-shared-pool",
        action="store_true",
        help="Explicitly match a shared-pool protocol, not held-out testing.",
    )
    p.add_argument("--train-labels")
    p.add_argument("--test-labels")
    p.add_argument("--label-map", default="")
    p.add_argument("--test-label-map", default=None)
    p.add_argument("--cache-dir", default="./cache")
    p.add_argument("--output-dir", default="./protonet_results")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--skip-unknown-labels", action="store_true")
    p.add_argument("--no-deduplicate", action="store_true")
    p.add_argument("--fingerprint", choices=["stat", "sha256"], default="stat")
    p.add_argument("--packet-limit", type=int, default=256)
    p.add_argument("--idle-timeout", type=float, default=120.0)
    p.add_argument("--pcap-sampling-seed", type=int, default=2026)
    p.add_argument("--shuffle-labels-seed", type=int, default=0)
    p.add_argument("--height", type=int, default=3)
    p.add_argument("--seq-len", type=int, default=30)
    p.add_argument("--drop-seq-len", type=int, default=3)
    p.add_argument("--samples-per-label", type=int, default=100)
    p.add_argument("--tcp-aug", action="store_true")
    p.add_argument("--clean-test", action="store_true")

    for flag, default in [
        ("nagle", True),
        ("shift", True),
        ("loss", True),
        ("duplication", False),
    ]:
        p.add_argument(
            "--" + flag, action=argparse.BooleanOptionalAction, default=default
        )

    p.add_argument("--simulation-seeds", type=int, nargs=2, default=[2000, 2026])
    p.add_argument("--simulation-samples-perclass", type=int, default=20)
    p.add_argument("--tcp-config-json")
    p.add_argument("--n-way", type=int, default=None)
    p.add_argument("--k-shot", type=int, choices=[5, 10, 20], default=10)
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument(
        "--norm", choices=["batch", "group", "running-batch"], default="batch"
    )
    p.add_argument("--meta-lr", type=float, default=0.001)
    p.add_argument(
        "--target-count",
        choices=["effective", "learned"],
        default="effective",
        help="Effective = shared encoder + N*D prototype scalars; learned = shared encoder only.",
    )
    p.add_argument("--task-num", type=int, default=4)
    p.add_argument("--train-steps", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-only-checkpoint")

    return p


def smoke_test():
    torch.set_num_threads(1)
    seed_all(1)

    try:
        net = build_model(64)
        backend = "installed EasyFSL"
    except ImportError as exc:
        # Test-only stand-in
        print(f"EasyFSL unavailable ({exc}); using a synthetic-test reference only.")

        class Reference(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = build_encoder(64)

            def process_support_set(self, x, y):
                self.support_features = self.backbone(x)
                self.support_labels = y
                self.prototypes = torch.stack(
                    [
                        self.support_features[y == c].mean(0)
                        for c in y.unique(sorted=True)
                    ]
                )

            def forward(self, x):
                return -torch.cdist(self.backbone(x), self.prototypes)

        net = Reference()
        backend = "reference only"

    count = sum(p.numel() for p in net.parameters())
    assert count == 74880
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for n in (7, 8):
        xs = torch.randn(n * 5, 1, 3, 30)
        ys = torch.arange(n).repeat(5)
        xq = torch.randn(n * 15, 1, 3, 30)
        yq = torch.arange(n).repeat(15)
        before = [p.detach().clone() for p in net.parameters()]
        loss, acc = meta_step(net, opt, tuple(x.unsqueeze(0) for x in (xs, ys, xq, yq)))
        assert torch.isfinite(loss) and any(
            not torch.equal(p, q) for p, q in zip(net.parameters(), before)
        )

        net.eval()
        before = [p.detach().clone() for p in net.parameters()]
        with torch.no_grad():
            net.process_support_set(xs, ys)
            expected = torch.stack(
                [net.backbone(xs)[ys == i].mean(0) for i in range(n)]
            )
            torch.testing.assert_close(net.prototypes, expected)
            logits = net(xq)
            assert logits.shape == (15 * n, n)
            torch.testing.assert_close(logits, -torch.cdist(net.backbone(xq), expected))
            net.process_support_set(xs + 0.5, ys.roll(1))
            assert not torch.allclose(net.prototypes, expected)
            assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before))

        clear_episode(net)
        print(
            f"{n}-way: encoder={count}, prototypes={n * 64}, effective target={count + n * 64}"
        )
        net.train()

    args = SimpleNamespace(warmup=1, eval_seed=2, eval_episodes=2)
    metrics = evaluate(net, lambda: (xs, ys, xq, yq), args, torch.device("cpu"))
    assert metrics["adaptation_ms"] >= 0 and metrics["query_ms_per_episode"] >= 0
    assert metrics["eval_peak_memory_gb"] is None
    print(
        f"PASS ({backend}): training, prototype means, distance logits, task reset, parameter counts, evaluation timing"
    )


def main():
    args = parser().parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if (
        min(
            args.train_steps,
            args.eval_episodes,
            args.task_num,
            args.channels,
            args.log_every,
            args.q_query,
            args.height,
            args.seq_len,
        )
        < 1
        or args.warmup < 0
    ):
        raise ValueError("Positive sizes/steps and nonnegative warmup required")
    if args.tcp_aug and not any([args.nagle, args.shift, args.loss, args.duplication]):
        raise ValueError("--tcp-aug requires at least one simulator flag")
    if not args.train_pcap_dir:
        raise ValueError("--train-pcap-dir is required")

    train_path = Path(args.train_pcap_dir).resolve()
    test_path = Path(args.test_pcap_dir or args.train_pcap_dir).resolve()
    train_labels, test_labels = (
        parse_labels(args.train_labels),
        parse_labels(args.test_labels),
    )
    test_aug = args.tcp_aug and not args.clean_test
    test_map = args.label_map if args.test_label_map is None else args.test_label_map
    same_source = train_path == test_path
    if (
        same_source
        and not args.allow_shared_pool
        and not (
            train_labels and test_labels and not set(train_labels) & set(test_labels)
        )
    ):
        raise ValueError(
            "Specify held-out PCAP directories, disjoint label subsets, or explicitly --allow-shared-pool."
        )
    if (
        same_source
        and args.shuffle_labels_seed
        and not args.allow_shared_pool
        and (test_aug != args.tcp_aug or test_map != args.label_map)
    ):
        raise ValueError(
            "Disjoint shuffled label subsets require identical underlying label mapping."
        )

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())

    logging.basicConfig(level=logging.INFO)
    # Fail early if EasyFSL is not importable, before expensive PCAP work
    # Used by `smoke_test` (catch `ImportError`)
    from easyfsl.methods.prototypical_networks import PrototypicalNetworks

    seed_all(args.seed)
    cfg_train, data_train = load_data(args, train_path, args.label_map, args.tcp_aug)
    if same_source and test_aug == args.tcp_aug and test_map == args.label_map:
        cfg_test, data_test = cfg_train, data_train
    else:
        cfg_test, data_test = load_data(args, test_path, test_map, test_aug)

    tr = sorted(data_train) if train_labels is None else train_labels
    te = sorted(data_test) if test_labels is None else test_labels
    n = args.n_way if args.n_way is not None else min(len(tr), len(te))
    shape = (args.height, args.seq_len)
    train_ep = Episodes(cfg_train, data_train, tr, n, args.k_shot, args.q_query, shape)
    test_ep = Episodes(cfg_test, data_test, te, n, args.k_shot, args.q_query, shape)
    print(
        "train counts:",
        {c: len(data_train[c]) for c in tr},
        "test counts:",
        {c: len(data_test[c]) for c in te},
        "N-way:",
        n,
    )

    seed_all(args.seed)  # cache hit/miss does not change model/sampling RNG
    net = build_model(args.channels, args.norm).to(device)
    count = sum(p.numel() for p in net.parameters())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.eval_only_checkpoint:
        ckpt = torch.load(
            args.eval_only_checkpoint, map_location="cpu", weights_only=True
        )
        expected = dict(
            channels=args.channels,
            norm=args.norm,
            height=args.height,
            seq_len=args.seq_len,
        )
        if ckpt["model_config"] != expected:
            raise ValueError(
                "Checkpoint architecture/shape differs from evaluation config"
            )
        net.load_state_dict(ckpt["state_dict"])
        seconds = train_mem = None
    else:
        seconds, train_mem = train(net, train_ep, args, device)
        torch.save(
            dict(
                state_dict=net.state_dict(),
                model_config=dict(
                    channels=args.channels,
                    norm=args.norm,
                    height=args.height,
                    seq_len=args.seq_len,
                ),
            ),
            out / "protonet.pt",
        )

    seed_all(args.eval_seed)
    result = evaluate(net, test_ep, args, device)
    result.update(
        method="ProtoNet",
        dataset=args.dataset,
        n_way=n,
        k_shot=args.k_shot,
        q_query=args.q_query,
        train_labels=tr,
        test_labels=te,
        train_tcp_aug=args.tcp_aug,
        test_tcp_aug=test_aug,
        meta_model_params_m=count / 1e6,
        target_params_m=(
            count + n * args.channels if args.target_count == "effective" else count
        )
        / 1e6,
        target_learned_params_m=count / 1e6,
        target_effective_params_m=(count + n * args.channels) / 1e6,
        prototype_scalars=n * args.channels,
        embedding_dim=args.channels,
        prototype_params_m=n * args.channels / 1e6,
        target_count_protocol=args.target_count,
        distance="negative_unsquared_euclidean",
        gpu_hours=seconds / 3600
        if seconds is not None and device.type == "cuda"
        else None,
        training_seconds=seconds,
        train_peak_memory_gb=train_mem,
        peak_memory_gb=train_mem,  # paper: peak training memory per device
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch_version=str(torch.__version__),
        config=vars(args),
        split_protocol=(
            "shared_pool"
            if same_source and set(tr) & set(te)
            else "class_disjoint"
            if same_source
            else "separate_pcap_dirs"
        ),
    )
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2, allow_nan=False))

    fields = [
        "meta_model_params_m",
        "target_params_m",
        "gpu_hours",
        "adaptation_ms",
        "query_ms_per_episode",
        "peak_memory_gb",
    ]
    cells = ["N/A" if result[k] is None else f"{result[k]:.4f}" for k in fields]
    row = r"ProtoNet \cite{snell2017prototypical} & " + " & ".join(cells) + r" \\"
    (out / "efficiency_row.tex").write_text(row + "\n")
    print(row)


if __name__ == "__main__":
    main()
