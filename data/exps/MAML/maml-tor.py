"""MAML for HyperTor PCAP episodes, and run in the HyperTor environment."""

import argparse
import copy
import dataclasses
import json
import logging
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call, grad


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(n_way, channels=64, norm="batch"):
    layers = []
    for i in range(3):
        layers += [
            nn.Conv2d(1 if i == 0 else channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels, affine=True, track_running_stats=False)
            if norm == "batch"
            else nn.GroupNorm(1, channels),
            nn.ReLU(),
            nn.MaxPool2d((1, 2), ceil_mode=True),
        ]

    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, n_way)
    )


def support_loss(net, params, buffers, x, y):
    return F.cross_entropy(functional_call(net, (params, buffers), (x,)), y)


def task_loss(net, params, buffers, xs, ys, xq, yq, steps, lr):
    # `torch.func.grad` is differentiable: do not detach inner updates in meta-training
    gradient = grad(lambda p: support_loss(net, p, buffers, xs, ys))
    for _ in range(steps):
        g = gradient(params)
        params = {k: p - lr * g[k] for k, p in params.items()}

    logits = functional_call(net, (params, buffers), (xq,))
    return F.cross_entropy(logits, yq), (logits.argmax(-1) == yq).float().mean()


def adapt_eval(net, xs, ys, steps, lr):
    # Each episode starts from theta; no optimizer state or persistent mutations
    params = {
        k: p.detach().clone().requires_grad_(True) for k, p in net.named_parameters()
    }
    buffers = dict(net.named_buffers())
    with torch.enable_grad():
        for _ in range(steps):
            loss = support_loss(net, params, buffers, xs, ys)
            gs = torch.autograd.grad(loss, tuple(params.values()))
            params = {
                k: (p - lr * g).detach().requires_grad_(True)
                for (k, p), g in zip(params.items(), gs)
            }
    return {k: p.detach() for k, p in params.items()}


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
        if not 1 <= n_way <= len(labels) <= 8:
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
        self.aug = AugmentationConfig()  # TCP-Aug already applied by pcap_cache.py
        self.labels = labels

    def __call__(self):
        (xs, ys, _), (xq, yq, _) = self.gen.get_batches(
            [self.n_way * self.k, self.n_way * self.q], self.aug, [0, 0]
        )
        return xs.float(), ys.long(), xq.float(), yq.long()


def meta_step(net, optimizer, batch, steps, lr):
    params, buffers = dict(net.named_parameters()), dict(net.named_buffers())
    optimizer.zero_grad(set_to_none=True)
    # Full second-order MAML; accumulate the mean meta-gradient one task at a time.
    loss, acc = 0.0, 0.0
    for task in zip(*batch):
        l, a = task_loss(net, params, buffers, *task, steps, lr)
        (l / len(batch[0])).backward()
        loss = loss + l.detach() / len(batch[0])
        acc = acc + a.detach() / len(batch[0])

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
        loss, acc = meta_step(net, opt, batch, args.inner_steps, args.inner_lr)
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
    net.eval()  # Original BN(track_running_stats=False) still uses batch statistics
    buffers = dict(net.named_buffers())
    sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    adapt_times, query_times, accs = [], [], []

    def one(measured):
        xs, ys, xq, yq = to_device(episodes(), device)
        sync(device)
        start = time.perf_counter()
        params = adapt_eval(net, xs, ys, args.test_inner_steps, args.inner_lr)
        sync(device)
        middle = time.perf_counter()
        with torch.no_grad():
            logits = functional_call(net, (params, buffers), (xq,))

        sync(device)
        end = time.perf_counter()
        if measured:
            adapt_times.append((middle - start) * 1000.0)
            query_times.append((end - middle) * 1000.0)
            accs.append((logits.argmax(-1) == yq).float().mean().item() * 100.0)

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
    p.add_argument("--output-dir", default="./maml_results")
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
    p.add_argument("--norm", choices=["batch", "group"], default="batch")
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--test-inner-steps", type=int, default=None)
    p.add_argument("--inner-lr", type=float, default=0.1)
    p.add_argument("--meta-lr", type=float, default=0.001)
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
    net = build_model(3, 8)
    xs = torch.randn(2, 6, 1, 3, 30)
    ys = torch.arange(3).repeat(2).repeat(2, 1)
    xq = torch.randn(2, 9, 1, 3, 30)
    yq = torch.arange(3).repeat(3).repeat(2, 1)
    batch = (xs, ys, xq, yq)
    net2 = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    opt2 = torch.optim.Adam(net2.parameters(), lr=0.001)
    before = {k: p.detach().clone() for k, p in net.named_parameters()}
    l1, a1 = meta_step(net, opt, batch, 2, 0.1)
    # Independent reference: explicitly retain the inner-loop derivative graph
    opt2.zero_grad(set_to_none=True)

    for x, y, q, z in zip(*batch):
        ps = dict(net2.named_parameters())
        for _ in range(2):
            l = F.cross_entropy(functional_call(net2, ps, (x,)), y)
            gs = torch.autograd.grad(l, tuple(ps.values()), create_graph=True)
            ps = {k: p - 0.1 * g for (k, p), g in zip(ps.items(), gs)}
        (F.cross_entropy(functional_call(net2, ps, (q,)), z) / len(xs)).backward()

    assert torch.isfinite(l1)
    for p1, p2 in zip(net.parameters(), net2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    assert any(not torch.equal(p, before[k]) for k, p in net.named_parameters())
    after = {k: p.detach().clone() for k, p in net.named_parameters()}
    params = adapt_eval(net, xs[0], ys[0], 2, 0.1)
    assert all(torch.equal(p, after[k]) for k, p in net.named_parameters())
    assert any(not torch.equal(p, after[k]) for k, p in params.items())
    with torch.no_grad():
        assert functional_call(net, (params, {}), (xq[0],)).shape == (9, 3)

    for n in (7, 8):
        m = build_model(n)
        count = sum(p.numel() for p in m.parameters())
        assert count == 74880 + 65 * n
        print(f"{n}-way, 64 channels: {count} parameters")

    print(
        "PASS: CPU second-order meta-step (vs explicit autograd reference), adaptation, shapes, counts"
    )


def main():
    args = parser().parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if args.test_inner_steps is None:
        args.test_inner_steps = args.inner_steps
    if (
        min(
            args.inner_steps,
            args.test_inner_steps,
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
    net = build_model(n, args.channels, args.norm).to(device)
    count = sum(p.numel() for p in net.parameters())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only_checkpoint:
        ckpt = torch.load(
            args.eval_only_checkpoint, map_location="cpu", weights_only=True
        )
        expected = dict(
            n_way=n,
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
                    n_way=n,
                    channels=args.channels,
                    norm=args.norm,
                    height=args.height,
                    seq_len=args.seq_len,
                ),
            ),
            out / "maml.pt",
        )

    seed_all(args.eval_seed)
    result = evaluate(net, test_ep, args, device)
    result.update(
        method="MAML",
        dataset=args.dataset,
        n_way=n,
        k_shot=args.k_shot,
        q_query=args.q_query,
        train_labels=tr,
        test_labels=te,
        train_tcp_aug=args.tcp_aug,
        test_tcp_aug=test_aug,
        meta_model_params_m=count / 1e6,
        target_params_m=count / 1e6,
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
    row = r"MAML \cite{finn2017model} & " + " & ".join(cells) + r" \\"
    (out / "efficiency_row.tex").write_text(row + "\n")
    print(row)


if __name__ == "__main__":
    main()
