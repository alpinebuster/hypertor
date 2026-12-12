"""Native-byte NetMamba few-shot evaluation with the released checkpoint.

Raw captures: IPv4 TCP bidirectional flow grouping, then upstream byte encoder.
Flow PCAPs: upstream read_5hp_list. PNGs: upstream 40x40 grayscale format.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
from scapy.all import IP, TCP, PcapReader
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dataset.dataset_common import raw_packet_to_string, read_5hp_list
from src.models_net_mamba import net_mamba_classifier
from src.util.lr_decay import param_groups_lrd

CLASSES = (
    "Browsing",
    "Chat",
    "Email",
    "File Transfer",
    "P2P",
    "Audio",
    "Video",
    "VoIP",
)
ALIASES = {
    "browsing": 0,
    "chat": 1,
    "email": 2,
    "mail": 2,
    "filetransfer": 3,
    "ftp": 3,
    "sftp": 3,
    "p2p": 4,
    "torrent": 4,
    "audio": 5,
    "video": 6,
    "streaming": 6,
    "voip": 7,
}
OFFICIAL_SHA = "30537edbff2f7db69fe4c9bd157a5e50d932278beb7f70de7eb995a35fce35e3"
BYTE_LEN = 1600


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def class_id(value):
    if str(value).isdigit() and 0 <= int(value) < 8:
        return int(value)
    key = re.sub(r"[^a-z0-9]", "", str(value).lower())
    if key not in ALIASES:
        raise ValueError(f"Invalid class: {value!r}")
    return ALIASES[key]


def infer_label(relative, overrides):
    if relative in overrides:
        v = overrides[relative]
        return None if v is None else class_id(v)

    path = Path(relative)
    stem = re.sub(r"[\s_-]+", "-", path.stem.strip().lower())
    m = re.match(
        r"^(?:tor-)?(file-transfer|browsing|email|audio|video|voip|chat|mail|ftp|p2p)(?=\d|-|$)",
        stem,
    )
    if m:
        return class_id(m.group(1))
    if re.match(r"^(?:tor-?)?spotify", stem):
        return 5
    if re.match(r"^(?:tor-?)?(?:vimeo|youtube)", stem):
        return 6
    if re.match(r"^torrent(?=\d|-|$)", stem):
        return 4

    for part in reversed(path.parts[:-1]):
        key = re.sub(r"[^a-z0-9]", "", part.lower())
        if key in ALIASES or (key.isdigit() and 0 <= int(key) < 8 and part.isdigit()):
            # Numeric class directory allowed for already labeled upstream flow/PNG layouts.
            return class_id(part)

    raise ValueError(f"No reliable label for {relative!r}; supply --label-map JSON")


def parse_labels(text):
    if not text:
        return None

    labels = []
    for token in text.split(","):
        if "-" in token:
            a, b = map(int, token.split("-"))
            labels.extend(range(a, b + 1))
        else:
            labels.append(int(token))

    if (
        not labels
        or len(set(labels)) != len(labels)
        or any(i not in range(8) for i in labels)
    ):
        raise ValueError("Use unique global IDs in 0..7, e.g. 0-3,5-7")

    return labels


def setup_upstream(root):
    root = Path(root).resolve()
    if not (root / "src" / "models_net_mamba.py").is_file():
        raise FileNotFoundError(f"Not a NetMamba repository: {root}")
    for path in (root / "src", root / "dataset"):
        sys.path.insert(0, str(path))
    return root


def packet_prefix_to_array(parts):
    """Each upstream encoded packet is 640 hex characters; fill to 3200."""
    if not parts or len(parts) > 5 or any(len(p) != 640 for p in parts):
        raise ValueError("Invalid packet prefix")
    return np.frombuffer(
        bytes.fromhex("".join(parts).ljust(3200, "0")), dtype=np.uint8
    ).copy()


def capture_arrays(path, idle_timeout, min_packets):
    """Streaming PCAP reader. Group IPv4 TCP by bidirectional tuple per capture.
    New non-retransmitted opening SYN, idle gap or RST separates sessions.
    FIN alone is not a split (the other direction may still send).
    This grouping is an adapter, not NetMamba's external flow splitter.
    """
    flows = {}

    def finish(record):
        if len(record["parts"]) >= min_packets:
            return packet_prefix_to_array(record["parts"])
        return None

    with PcapReader(str(path)) as reader:
        for packet in reader:
            if IP not in packet or TCP not in packet:
                continue
            ip, tcp = packet[IP], packet[TCP]
            # Only TCP directly carried by the outer IPv4 header
            if int(ip.proto) != 6 or not isinstance(ip.payload, TCP):
                continue

            src, dst = (str(ip.src), int(tcp.sport)), (str(ip.dst), int(tcp.dport))
            key = tuple(sorted((src, dst)))
            now = float(packet.time)
            flags = int(tcp.flags)
            opening = bool(flags & 2) and not bool(flags & 16)
            syn_id = (src, int(tcp.seq)) if opening else None
            r = flows.get(key)
            if r is not None and (
                now - r["last"] > idle_timeout or (opening and r["syn"] != syn_id)
            ):
                out = finish(r)
                if out is not None:
                    yield out
                r = None
            if r is None:
                r = {"last": now, "syn": syn_id, "parts": []}
                flows[key] = r
            r["last"] = max(now, r["last"])
            if len(r["parts"]) < 5:
                # Upstream function modifies IP addresses in place; tuple was already captured.
                try:
                    header, payload = raw_packet_to_string(
                        packet, remove_ip=True, keep_payload=True
                    )
                    part = header + payload
                    if len(part) != 640:
                        raise ValueError("Unexpected byte layout")
                except Exception:
                    part = "0" * 640  # same fallback as official read_5hp_list
                r["parts"].append(part)
            if flags & 4:
                out = finish(r)
                if out is not None:
                    yield out
                del flows[key]

    for r in flows.values():
        out = finish(r)
        if out is not None:
            yield out


def file_arrays(path, args):
    if args.input_kind == "capture":
        yield from capture_arrays(path, args.idle_timeout, args.min_packets)
    elif args.input_kind == "flow":
        # The input must already contain one flow, split using the chosen protocol
        # Official converter pads short flows; `--min-packets` applies to capture mode only
        value = read_5hp_list(
            str(path), if_augment=False, remove_ip=True, keep_payload=True
        )[0]["data"]
        yield np.asarray(value, dtype=np.uint8)
    else:
        with Image.open(path) as image:
            if image.size != (40, 40):
                raise ValueError(f"Expected native 40x40 NetMamba PNG: {path}")
            yield np.asarray(image.convert("L"), dtype=np.uint8).reshape(-1).copy()


def prepare_data(args, root):
    path = Path(args.pcap_dir).resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)

    overrides = json.loads(Path(args.label_map).read_text()) if args.label_map else {}
    if not isinstance(overrides, dict):
        raise ValueError(
            "Label map must be a JSON object: relative filename -> class ID/name/null"
        )

    suffixes = {".png"} if args.input_kind == "png" else {".pcap", ".pcapng"}
    files = []
    for f in sorted(path.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in suffixes:
            continue

        rel = f.relative_to(path).as_posix()
        try:
            label = infer_label(rel, overrides)
        except ValueError:
            if not args.skip_unknown_labels:
                raise
            print(f"Skipping unknown label: {rel}", flush=True)
            continue

        if label is not None:
            stat = f.stat()
            files.append((rel, label, stat.st_size, stat.st_mtime_ns))

    if not files:
        raise ValueError(f"No labeled {args.input_kind} files in {path}")

    signature = {
        "schema": 3,
        "root": str(path),
        "kind": args.input_kind,
        "files": files,
        "idle_timeout": args.idle_timeout,
        "min_packets": args.min_packets,
        "samples_per_label": args.samples_per_label,
        "data_seed": args.data_seed,
        "upstream_encoder_sha256": sha256(root / "dataset" / "dataset_common.py"),
        "adapter_sha256": sha256(Path(__file__)),
    }
    fingerprint = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{args.dataset}_{fingerprint[:24]}.npz"
    if cache.is_file() and not args.rebuild_cache:
        with np.load(cache, allow_pickle=False) as z:
            if str(z["fingerprint"].item()) != fingerprint:
                raise ValueError("Byte cache fingerprint mismatch")
            data = {int(k[6:]): z[k] for k in z.files if k.startswith("class_")}

        print(f"Using native byte cache: {cache}", flush=True)
        return data, fingerprint

    rng = np.random.default_rng(args.data_seed)
    data = defaultdict(list)
    counts = defaultdict(int)
    for i, (rel, label, _, _) in enumerate(files, 1):
        for arr in file_arrays(path / rel, args):
            if arr.shape != (BYTE_LEN,) or arr.dtype != np.uint8:
                raise ValueError(
                    f"Invalid upstream byte array from {rel}: {arr.shape}/{arr.dtype}"
                )

            counts[label] += 1
            pool = data[label]
            limit = args.samples_per_label
            if not limit or len(pool) < limit:
                pool.append(arr)
            else:
                j = int(rng.integers(counts[label]))
                if j < limit:
                    pool[j] = arr

        if i % 50 == 0 or i == len(files):
            print(
                f"Prepared {i}/{len(files)} files; flows seen={sum(counts.values())}",
                flush=True,
            )

    data = {k: np.stack(v) for k, v in data.items() if v}
    if not data:
        raise ValueError("No eligible byte flows extracted")

    temp = cache.with_name(cache.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temp,
        fingerprint=np.array(fingerprint),
        **{f"class_{k}": v for k, v in data.items()},
    )
    os.replace(temp, cache)
    print(f"Saved {cache}; original class counts={dict(counts)}", flush=True)

    return data, fingerprint


def choose_classes(data, args):
    labels = parse_labels(args.labels) or sorted(data)
    missing = sorted(set(labels) - set(data))
    if missing:
        raise ValueError(f"Missing global classes {missing}; present={sorted(data)}")

    n_way = args.n_way if args.n_way is not None else len(labels)
    if not 2 <= n_way <= min(8, len(labels)):
        raise ValueError(f"N-way={n_way} incompatible with available labels={labels}")

    required = (
        args.k_shot + args.q_query if args.disjoint else max(args.k_shot, args.q_query)
    )
    small = {k: len(data[k]) for k in labels if len(data[k]) < required}
    if small:
        raise ValueError(
            f"Need {required} flows/class, insufficient: {small}; do not silently drop classes"
        )

    return labels, n_way


def sample_episode(data, labels, n_way, k, q, rng, disjoint=False):
    selected = rng.choice(labels, size=n_way, replace=False).tolist()
    sx, sy, qx, qy = [], [], [], []
    for local, global_id in enumerate(selected):
        pool = data[global_id]
        if disjoint:
            ids = rng.choice(len(pool), size=k + q, replace=False)
            si, qi = ids[:k], ids[k:]
        else:
            si = rng.choice(len(pool), size=k, replace=False)
            qi = rng.choice(len(pool), size=q, replace=False)

        sx.append(pool[si])
        sy.extend([local] * k)
        qx.append(pool[qi])
        qy.extend([local] * q)

    def shuffle(xs, ys):
        xs, ys = np.concatenate(xs), np.asarray(ys, dtype=np.int64)
        p = rng.permutation(len(ys))
        return xs[p], ys[p]

    xs, ys = shuffle(sx, sy)
    xq, yq = shuffle(qx, qy)
    return xs, ys, xq, yq


def normalized(x, device):
    return (
        torch.from_numpy(x)
        .to(device=device, dtype=torch.float32)
        .reshape(-1, 1, 40, 40)
        .div_(255.0)
        .sub_(0.5)
        .div_(0.5)
    )


def load_official(args, n_way, device):
    path = Path(args.checkpoint)
    digest = sha256(path)
    if digest.lower() != args.checkpoint_sha256.lower():
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: {digest}. Expected {args.checkpoint_sha256}"
        )

    # Official checkpoint includes optimizer/argparse metadata; load only the verified, trusted file
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    model = net_mamba_classifier(
        byte_length=1600, num_classes=n_way, drop_path_rate=args.drop_path
    )
    target = model.state_dict()
    source = {}
    for k, v in target.items():
        if k.startswith("head."):
            continue
        if k not in state or state[k].shape != v.shape:
            raise ValueError(
                f"Missing or incompatible pretrained tensor {k}: expected {tuple(v.shape)}"
            )
        source[k] = state[k]

    msg = model.load_state_dict(source, strict=False)
    if set(msg.missing_keys) != {"head.weight", "head.bias"} or msg.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint load report: {msg}")

    model = model.to(device)
    source = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("head.")
    }
    print(
        f"Loaded {len(source)} encoder tensors, decoder ignored; SHA256={digest}",
        flush=True,
    )

    return model, source, digest


def make_optimizer(model, args, group_fn):
    groups = group_fn(
        model,
        args.weight_decay,
        no_weight_decay_list=model.no_weight_decay(),
        layer_decay=args.layer_decay,
    )
    for group in groups:
        # Upstream training scheduler normally applies lr_scale; here LR is constant.
        group["lr"] = args.ft_lr * group["lr_scale"]
    return torch.optim.AdamW(groups, lr=args.ft_lr)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    return (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    )


def run_episode(model, source, episode, args, device, group_fn):
    xs, ys, xq, yq = episode
    xs, xq = normalized(xs, device), normalized(xq, device)
    ys, yq = torch.from_numpy(ys).to(device), torch.from_numpy(yq).to(device)
    # Input transfer and normalization excluded consistently with other baseline timers
    model.zero_grad(set_to_none=True)
    sync(device)
    reset_peak(device)
    start = time.perf_counter()
    with torch.no_grad():
        model.load_state_dict(source, strict=False)
        nn.init.trunc_normal_(model.head.weight, std=2e-5)
        nn.init.zeros_(model.head.bias)

    model.train()
    optimizer = make_optimizer(model, args, group_fn)
    mb = args.ft_batch_size or len(ys)
    for _ in range(args.ft_steps):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(ys), device=device)
        # Each update uses every labeled support sample, accumulated in microbatches
        for ids in order.split(mb):
            loss = F.cross_entropy(
                model(xs[ids]),
                ys[ids],
                label_smoothing=args.label_smoothing,
                reduction="sum",
            ) / len(ys)
            loss.backward()
            del loss

        optimizer.step()

    model.zero_grad(set_to_none=True)
    del optimizer
    model.eval()

    sync(device)
    adapt_ms = (time.perf_counter() - start) * 1000
    adapt_peak = peak(device)
    reset_peak(device)
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        logits = torch.cat(
            [model(x) for x in xq.split(args.query_batch_size or len(xq))], dim=0
        )

    sync(device)
    query_ms = (time.perf_counter() - start) * 1000
    query_peak = peak(device)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite query logits; check LR/checkpoint/CUDA")
    accuracy = (logits.argmax(1) == yq).float().mean().item() * 100

    return accuracy, adapt_ms, query_ms, adapt_peak, query_peak


def summary(records, args, model, source, digest, labels, n_way, fingerprint, device):
    arr = np.asarray([r[:3] for r in records], dtype=float)

    def mem(i):
        return max(r[i] for r in records) if device.type == "cuda" else None

    adap_mem, q_mem = mem(3), mem(4)
    eval_mem = max(adap_mem, q_mem) if adap_mem is not None else None
    ft_gpu_h = float(arr[:, 1].sum() / 3.6e6) if device.type == "cuda" else None
    target = sum(p.numel() for p in model.parameters()) / 1e6
    encoder = (
        sum(p.numel() for k, p in model.named_parameters() if not k.startswith("head."))
        / 1e6
    )
    result = dict(
        method="NetMamba",
        dataset=args.dataset,
        n_way=n_way,
        k_shot=args.k_shot,
        q_query=args.q_query,
        available_global_labels=labels,
        input_byte_length=BYTE_LEN,
        tcp_aug=None,
        meta_model_params_m=None,
        target_params_m=target,
        encoder_params_m=encoder,
        head_params_m=target - encoder,
        offline_pretrain_gpu_hours=None,
        gpu_hours=ft_gpu_h if args.gpu_hours_scope == "adaptation" else None,
        gpu_hours_scope=args.gpu_hours_scope,
        adaptation_gpu_hours=ft_gpu_h,
        accuracy_pct=float(arr[:, 0].mean()),
        episode_accuracy_std_pct=float(arr[:, 0].std(ddof=1)) if len(arr) > 1 else None,
        adaptation_ms=float(arr[:, 1].mean()),
        query_ms_per_episode=float(arr[:, 2].mean()),
        adaptation_p50_ms=float(np.percentile(arr[:, 1], 50)),
        adaptation_p95_ms=float(np.percentile(arr[:, 1], 95)),
        query_p50_ms=float(np.percentile(arr[:, 2], 50)),
        query_p95_ms=float(np.percentile(arr[:, 2], 95)),
        train_peak_memory_gb=None,
        adaptation_peak_memory_gb=adap_mem,
        query_peak_memory_gb=q_mem,
        eval_peak_memory_gb=eval_mem,
        peak_memory_scope=args.peak_scope,
        peak_memory_gb={
            "offline": None,
            "adaptation": adap_mem,
            "evaluation": eval_mem,
        }[args.peak_scope],
        eval_episodes=len(records),
        checkpoint_sha256=digest,
        data_fingerprint=fingerprint,
        device=str(device),
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        config=vars(args),
    )
    return result


def save_result(result, records, args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    def f(v, d):
        return "N/A" if v is None else f"{v:.{d}f}"

    row = (
        r"NetMamba \cite{wang2024netmamba}"
        + " & "
        + " & ".join(
            f(result[k], d)
            for k, d in [
                ("meta_model_params_m", 4),
                ("target_params_m", 4),
                ("gpu_hours", 4),
                ("adaptation_ms", 3),
                ("query_ms_per_episode", 3),
                ("peak_memory_gb", 4),
            ]
        )
        + r" \\"
        + "\n"
    )
    (out / "efficiency_row.tex").write_text(row)
    (out / "accuracy_cells.tex").write_text(f(result["accuracy_pct"], 2) + " & N/A\n")
    np.savetxt(
        out / "episodes.csv",
        np.array(
            [
                [i + 1, *[np.nan if v is None else v for v in r]]
                for i, r in enumerate(records)
            ]
        ),
        delimiter=",",
        header="episode,accuracy_pct,adaptation_ms,query_ms,adapt_peak_gb,query_peak_gb",
        comments="",
    )


def evaluate(
    model, source, data, labels, n_way, args, device, group_fn, digest, fingerprint
):
    records = []
    for i in range(-args.warmup, args.eval_episodes):
        # Independent per-episode seeds; warmup count cannot change measured episodes
        rng = np.random.default_rng(
            np.random.SeedSequence([args.eval_seed, int(i < 0), abs(i)])
        )
        torch.manual_seed(
            (
                args.seed
                + 1000003 * (i + args.warmup if i < 0 else i)
                + int(i < 0) * 99991
            )
            % (2**32)
        )
        episode = sample_episode(
            data, labels, n_way, args.k_shot, args.q_query, rng, args.disjoint
        )
        r = run_episode(model, source, episode, args, device, group_fn)
        if i >= 0:
            records.append(r)
            if (i + 1) % args.log_every == 0 or i + 1 == args.eval_episodes:
                print(
                    f"Episode {i + 1}/{args.eval_episodes}: mean acc={np.mean([x[0] for x in records]):.2f}%, adapt={r[1]:.2f} ms, query={r[2]:.2f} ms",
                    flush=True,
                )

    result = summary(
        records, args, model, source, digest, labels, n_way, fingerprint, device
    )
    save_result(result, records, args)
    print(
        json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2),
        flush=True,
    )


def reference_test(args):
    # Reference control-flow test, deliberately not a substitute for real Mamba
    torch.set_num_threads(1)
    rng = np.random.default_rng(10)
    data = {
        k: rng.integers(0, 256, size=(12, 1600), dtype=np.uint8)
        for k in (0, 1, 2, 3, 5, 6, 7)
    }

    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(1600, 8)
            self.head = nn.Linear(8, 7)

        def forward(self, x):
            return self.head(self.encoder(x.flatten(1)).relu())

        def no_weight_decay(self):
            return set()

    def groups(m, *a, **kw):
        return [{"params": list(m.parameters()), "lr_scale": 1.0}]

    m = Reference()
    source = {
        k: v.clone() for k, v in m.state_dict().items() if not k.startswith("head.")
    }
    args.k_shot = 2
    args.q_query = 3
    args.ft_steps = 2
    args.ft_batch_size = 4
    args.query_batch_size = 0

    labels, n = choose_classes(data, args)
    assert n == 7 and 4 not in labels
    ep = sample_episode(data, labels, n, 2, 3, rng, True)
    assert ep[0].shape == (14, 1600) and ep[2].shape == (21, 1600)
    assert set(ep[1]) == set(range(7)) and set(ep[3]) == set(range(7))
    assert normalized(
        np.array([[0, 255] * 800], dtype=np.uint8), torch.device("cpu")
    ).flatten()[:2].tolist() == [-1, 1]
    assert packet_prefix_to_array(["ab" * 320]).tolist() == [171] * 320 + [0] * 1280
    assert (
        infer_label("tor-email1.pcap", {}) == 2 and infer_label("P2P/abc.pcap", {}) == 4
    )

    torch.manual_seed(12)
    r1 = run_episode(m, source, ep, args, torch.device("cpu"), groups)
    assert any(not torch.equal(v, m.state_dict()[k]) for k, v in source.items())
    first = {k: v.clone() for k, v in m.state_dict().items()}
    torch.manual_seed(12)
    r2 = run_episode(m, source, ep, args, torch.device("cpu"), groups)
    assert r1[0] == r2[0] and all(
        torch.equal(v, m.state_dict()[k]) for k, v in first.items()
    )
    print(
        "CPU reference smoke test passed: 7-way sparse IDs, normalization, byte layout, fine-tuning and independent reset. Not a Mamba CUDA test."
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parent
    p.add_argument("--netmamba-root", default=str(default_root))
    p.add_argument(
        "--dataset", choices=["cicdarknet", "tcub", "safesurf2025", "sc"], default="sc"
    )
    p.add_argument(
        "--pcap-dir", help="Target evaluation pool (not a source-training pool)"
    )
    p.add_argument(
        "--input-kind", choices=["capture", "flow", "png"], default="capture"
    )
    p.add_argument("--cache-dir", default="./byte_cache")
    p.add_argument("--label-map", default="")
    p.add_argument("--skip-unknown-labels", action="store_true")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--idle-timeout", type=float, default=120)
    p.add_argument("--min-packets", type=int, default=1)
    p.add_argument(
        "--samples-per-label",
        type=int,
        default=0,
        help="0 retains all flows; positive values use reservoir sampling",
    )
    p.add_argument("--data-seed", type=int, default=2026)
    p.add_argument("--labels", default="")
    p.add_argument("--n-way", type=int)
    p.add_argument("--k-shot", type=int, default=10)
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument(
        "--disjoint",
        action="store_true",
        help="Optional distinct support/query flow indices; default independent sampling",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Defaults to NETMAMBA_ROOT/checkpoints/pre-train.pth",
    )
    p.add_argument("--checkpoint-sha256", default=OFFICIAL_SHA)
    p.add_argument("--ft-steps", type=int, default=20)
    p.add_argument("--ft-lr", type=float, default=5e-4)
    p.add_argument(
        "--ft-batch-size",
        type=int,
        default=16,
        help="Support microbatch size; 0 means entire support set per forward",
    )
    p.add_argument(
        "--query-batch-size",
        type=int,
        default=0,
        help="0 means whole query episode in one forward",
    )
    p.add_argument("--layer-decay", type=float, default=0.75)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--gpu-hours-scope", choices=["offline", "adaptation"], default="offline"
    )
    p.add_argument(
        "--peak-scope",
        choices=["offline", "adaptation", "evaluation"],
        default="adaptation",
    )
    p.add_argument(
        "--output-dir", default="./results/netmamba/sc/10shot/no_aug/seed2026"
    )
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--cuda-smoke-test", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.smoke_test:
        reference_test(args)
        return

    if (
        min(
            args.k_shot, args.q_query, args.ft_steps, args.eval_episodes, args.log_every
        )
        < 1
        or min(
            args.ft_batch_size,
            args.query_batch_size,
            args.samples_per_label,
            args.warmup,
            args.seed,
            args.eval_seed,
            args.data_seed,
        )
        < 0
    ):
        raise ValueError("Invalid count or seed")
    if (
        not 1 <= args.min_packets <= 5
        or args.idle_timeout <= 0
        or args.ft_lr <= 0
        or not 0 < args.layer_decay <= 1
        or not 0 <= args.label_smoothing <= 1
        or not 0 <= args.drop_path < 1
        or args.weight_decay < 0
    ):
        raise ValueError("Invalid preprocessing or optimizer configuration")

    root = setup_upstream(args.netmamba_root)
    if args.checkpoint is None:
        args.checkpoint = str(root / "checkpoints" / "pre-train.pth")
    if args.cuda_smoke_test:
        args.k_shot = 1
        args.q_query = 1
        args.ft_steps = 1
        args.eval_episodes = 1
        args.warmup = 0
        rng = np.random.default_rng(1)
        labels = list(range(7 if args.n_way == 7 else 8))
        n_way = len(labels)
        data = {k: rng.integers(0, 256, size=(3, 1600), dtype=np.uint8) for k in labels}
        fingerprint = "synthetic_cuda_smoke"
    else:
        if not args.pcap_dir:
            raise ValueError("--pcap-dir is required")
        data, fingerprint = prepare_data(args, root)
        print(
            "Class counts:",
            {f"{k}:{CLASSES[k]}": len(v) for k, v in sorted(data.items())},
            flush=True,
        )
        if args.prepare_only:
            return
        labels, n_way = choose_classes(data, args)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Official NetMamba fused operators require CUDA; use `--smoke-test` for CPU reference test"
        )

    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, source, digest = load_official(args, n_way, device)
    if args.cuda_smoke_test:
        ep = sample_episode(data, labels, n_way, 1, 1, np.random.default_rng(42), True)
        print(
            "Official CUDA smoke:",
            run_episode(model, source, ep, args, device, param_groups_lrd),
            flush=True,
        )
        return

    print(
        f"{n_way}-way {args.k_shot}-shot; classes={labels}; independent sampling={not args.disjoint}",
        flush=True,
    )
    evaluate(
        model,
        source,
        data,
        labels,
        n_way,
        args,
        device,
        param_groups_lrd,
        digest,
        fingerprint,
    )


if __name__ == "__main__":
    """
    python netmamba_byte_tor.py \
        --dataset sc \
        --pcap-dir /data/sc/test \
        --input-kind capture \
        --cache-dir /data/netmamba_byte_cache/sc \
        --prepare-only
    """
    main()
