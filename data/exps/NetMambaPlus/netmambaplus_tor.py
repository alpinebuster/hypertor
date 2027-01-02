"""Official NetMamba+ `fuse3_mamba` few-shot fine-tuning from a paired NPZ cache."""

import argparse, csv, hashlib, json, math, random, sys, time
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from hypertor.core.run_directories import resolve_output_dir
from hypertor.core.experiment_artifacts import (
    finish_experiment,
    start_experiment,
    update_experiment_data,
)
from hypertor.core.metrics import class_balanced_accuracy
from hypertor.core.episode_capacity import count_for_class
from hypertor.core.episode_capacity import apply_adaptive_query
from hypertor.core.episode_capacity import required_test_flows
from hypertor.aug.tcp.netmambaplus import support_views


DEFAULT_SEQLEN = 20
BYTE_PACKET_NUM = 10
HEADER_BYTES = 80
PAYLOAD_BYTES = 80
BYTES_PER_PACKET = HEADER_BYTES + PAYLOAD_BYTES
BYTE_LEN = BYTE_PACKET_NUM * BYTES_PER_PACKET
CACHE_SCHEMA = 15
BYTE_ENCODING = {
    "packet_count": BYTE_PACKET_NUM,
    "encoder": "NetMambaPlus.dataset_mm_bi_common.get_packet_feature",
    "flow_mode": "bi",
    "packets_per_flow": BYTE_PACKET_NUM,
    "header_bytes": HEADER_BYTES,
    "payload_bytes": PAYLOAD_BYTES,
    "bytes_per_packet": BYTES_PER_PACKET,
    "byte_length": BYTE_LEN,
    "merge_packet_bytes": True,
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def compact_cache_metadata(metadata):
    """Keep provenance/counts while excluding duplicated config and flow-ID manifests."""
    keys = (
        "schema", "dataset", "pool", "split_protocol", "train_fraction",
        "split_seed", "minimum_test_flows", "k_shot", "q_query",
        "adaptive_query", "split_manifest_sha256", "cache_key", "split_stats",
        "train_flow_counts", "test_flow_counts", "eligible_flow_counts",
        "duplicate_pcap_files", "seq_len", "size_key", "input_features",
        "sequence_source_features", "byte_length", "byte_encoding",
        "byte_debias", "byte_backend", "byte_source", "length_definition",
        "sequence_source", "iat_unit", "raw_time_representation",
        "clean_sequence_source", "iat_policy", "direction_definition",
        "effective_capture_modes", "effective_parser_backends",
        "effective_flow_modes", "fallback_pcaps", "byte_augmentation",
        "aug_variants", "support_augmented_samples", "test_augmented_samples",
        "augmentation_protocol", "include_udp", "pcap_flow_mode",
        "pcap_backend", "idle_timeout", "active_timeout", "deduplicate",
        "protocol_counts", "tcp_config",
    )
    return {key: metadata[key] for key in keys if key in metadata}


def parse_labels(text):
    if not text:
        return None

    out = []
    for x in text.split(","):
        if "-" in x:
            lo, hi = map(int, x.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(x))

    if len(out) != len(set(out)) or any(x not in range(8) for x in out):
        raise ValueError("invalid class list")

    return out


def validate_sequence_source(meta):
    from hypertor.core.pcap_cache import FLOW_MODE, sequence_source_from_manifest
    if (
        meta.get("schema") != CACHE_SCHEMA
        or meta.get("byte_encoding") != BYTE_ENCODING
        or meta.get("byte_debias") not in ("zero_ip_port", "none")
    ):
        raise ValueError(
            "Outdated NetMamba+ byte layout; rerun prepare_netmambaplus_tor.py"
        )
    if meta.get("byte_backend") != "darkflow" or meta.get("byte_source") != "darkflow_frame_decoder":
        raise ValueError("NetMamba+ byte inputs must be decoded by DarkFlow native byte parser")
    captures = meta.get("effective_capture_modes")
    expected = sequence_source_from_manifest(meta.get("pcap_backend"), captures)
    if (meta.get("pcap_flow_mode") != FLOW_MODE
        or meta.get("sequence_source") != expected
        or (any(row.get("fallback_reason") for row in captures)
            and meta.get("pcap_fallback_backend") != "none")):
        raise ValueError("Invalid paired cache backend/sequence provenance")


def load_data(path, pool="test", expected_seqlen=DEFAULT_SEQLEN):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"].item()))
        b, s, t, sa, ta, y, ids, protocols = (
            z[x]
            for x in [
                "bytes",
                "sizes",
                "intervals",
                "aug_sizes",
                "aug_intervals",
                "labels",
                "flow_id",
                "protocols",
            ]
        )

        if meta.get("schema") != CACHE_SCHEMA:
            raise ValueError("Outdated NetMamba+ cache; rerun prepare_netmambaplus_tor.py")
        raw, headers = z["raw_sequence"], z["tcp_headers"]

    validate_sequence_source(meta)

    if (
        meta.get("schema") != CACHE_SCHEMA
        or meta.get("input_features") != [
            "native_packet_bytes",
            "signed_packet_size_sequence"
            if meta.get("size_key") == "signed_sizes"
            else "packet_size_sequence",
            "packet_inter_arrival_time_sequence",
        ]
        or meta.get("sequence_source_features")
        != ["pkt_dir_seq", "pkt_len_seq", "pkt_usec_seq"]
        or meta.get("aug_variants") != 0
        or meta.get("support_augmented_samples") != 0
        or meta.get("test_augmented_samples") != 0
        or meta.get("augmentation_protocol") != "disabled_clean_support_clean_query"
        or meta.get("pool") != pool
        or meta.get("split_protocol") != "hypertor_flow_level_class_stratified"
    ):
        raise ValueError(
            "Expected a current HyperTor clean-only split cache; "
            "rerun prepare_netmambaplus_tor.py"
        )
    manifest = meta["split_manifest"]
    digest = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if digest != meta["split_manifest_sha256"]:
        raise ValueError("Invalid split manifest checksum")

    train_ids = [fid for rows in manifest["train"].values() for fid in rows]
    expected = [
        (int(c), fid)
        for c, rows in sorted(manifest[pool].items(), key=lambda x: int(x[0]))
        for fid in rows
    ]
    expected_ids = [fid for _, fid in expected]
    test_ids = [fid for rows in manifest["test"].values() for fid in rows]
    if len(set(train_ids + test_ids)) != len(train_ids) + len(test_ids):
        raise ValueError("Duplicate or overlapping Train/Test Flow IDs")
    if not np.array_equal(ids, np.asarray(expected_ids)) or not np.array_equal(
        y, np.asarray([c for c, _ in expected], dtype=np.int64)
    ):
        raise ValueError("Paired cache rows do not match the ordered Flow manifest")

    m = len(y)
    if (
        meta.get("schema") != CACHE_SCHEMA
        or meta.get("input_features") != [
            "native_packet_bytes",
            "signed_packet_size_sequence"
            if meta.get("size_key") == "signed_sizes"
            else "packet_size_sequence",
            "packet_inter_arrival_time_sequence",
        ]
        or meta.get("sequence_source_features")
        != ["pkt_dir_seq", "pkt_len_seq", "pkt_usec_seq"]
        or sa.shape[1] != 0
        or meta.get("test_augmented_samples") != 0
        or meta.get("support_augmented_samples") != 0
        or meta["seq_len"] != expected_seqlen
        or raw.shape != (m, 15, expected_seqlen)
        or raw.dtype != np.float64
        or not np.isfinite(raw).all()
        or not np.isin(raw[:, 0], [-1, 0, 1]).all()
        or not np.any(raw[:, 0] != 0, axis=1).all()
        or headers.shape != (m, expected_seqlen)
        or headers.dtype != np.uint8
        or b.shape != (m, BYTE_LEN)
        or b.dtype != np.uint8
        or s.shape != (m, expected_seqlen)
        or t.shape != (m, expected_seqlen)
        or sa.ndim != 3
        or sa.shape[0] != m
        or sa.shape[1] != 0
        or sa.shape[2] != expected_seqlen
        or sa.shape != ta.shape
        or ids.shape != (m,)
        or protocols.shape != (m,)
        or protocols.dtype != np.uint8
        or not np.isin(protocols, [1, 6, 17, 58]).all()
        or len(set(ids.tolist())) != m
        or y.shape != (m,)
        or not np.isin(y, range(8)).all()
    ):
        raise ValueError("invalid paired cache")
    if any(not np.isfinite(a).all() for a in [s, t, sa, ta]):
        raise ValueError("non-finite inputs")

    lim = 3000 if meta["size_key"] == "signed_sizes" else 1500
    if any(((a < 0) | (a > lim)).any() for a in [s, sa]):
        raise ValueError("invalid native normalization")

    return dict(
        bytes=b,
        sizes=s,
        intervals=t,
        raw_sequence=raw,
        tcp_headers=headers,
        aug_sizes=sa,
        aug_intervals=ta,
        labels=y,
        ids=ids,
        protocols=protocols,
        meta=meta,
    )


def make_episode(data, labels, n, k, q, rng, disjoint=True):
    classes = rng.choice(labels, n, replace=False)
    si, qi, sy, qy = [], [], [], []
    for local, c in enumerate(classes):
        k_class = count_for_class(k, int(c))
        q_class = count_for_class(q, int(c))
        pool = np.flatnonzero(data["labels"] == c)
        if disjoint:
            inds = rng.choice(pool, k_class + q_class, replace=False)
            a, b = inds[:k_class], inds[k_class:]
        else:
            a = rng.choice(pool, k_class, replace=False)
            b = rng.choice(pool, q_class, replace=False)

        si.extend(a)
        qi.extend(b)
        sy.extend([local] * k_class)
        qy.extend([local] * q_class)

    s = rng.permutation(len(si))
    qperm = rng.permutation(len(qi))

    return (
        np.asarray(si)[s],
        np.asarray(sy)[s],
        np.asarray(qi)[qperm],
        np.asarray(qy)[qperm],
        classes,
    )


def tensors(data, idx, labels, device, include_aug=False):
    b = (
        torch.as_tensor(data["bytes"][idx], device=device)
        .float()
        .reshape(-1, 1, 1, BYTE_LEN)
        / 127.5
        - 1
    )
    s = torch.as_tensor(data["sizes"][idx], device=device, dtype=torch.float32)
    t = torch.as_tensor(data["intervals"][idx], device=device, dtype=torch.float32)
    y = torch.as_tensor(labels, device=device, dtype=torch.long)
    tcp_mask = torch.as_tensor(
        data["protocols"][idx] == 6, device=device, dtype=torch.bool
    )
    # Even an FT support starts clean. Only attach raw metadata for generating
    # temporary augmentation views inside run_episode; query never receives it.
    raw = (data["raw_sequence"][idx], data["tcp_headers"][idx]) if include_aug else None
    size_key = data["meta"]["size_key"] if include_aug else None
    return b, s, t, y, raw, size_key, tcp_mask


def resize_fuse3_pos_embed(pos_embed, target_seq_len, num_byte_patches):
    """Resize only the size/IAT position grids; preserve byte positions exactly."""
    source_len = int(pos_embed.shape[1])
    extra_len = int(num_byte_patches) + 3  # size CLS, IAT CLS, byte patches + byte CLS
    sequence_tokens = source_len - extra_len
    if sequence_tokens <= 0 or sequence_tokens % 2:
        raise ValueError(
            f"Cannot infer NetMamba+ source sequence length from pos_embed {tuple(pos_embed.shape)}"
        )
    source_seq_len = sequence_tokens // 2
    if source_seq_len == int(target_seq_len):
        return pos_embed

    size_tokens = pos_embed[:, :source_seq_len]
    size_cls = pos_embed[:, source_seq_len : source_seq_len + 1]
    iat_start = source_seq_len + 1
    iat_tokens = pos_embed[:, iat_start : iat_start + source_seq_len]
    iat_cls = pos_embed[:, iat_start + source_seq_len : iat_start + source_seq_len + 1]
    byte_tokens = pos_embed[:, iat_start + source_seq_len + 1 :]
    if byte_tokens.shape[1] != int(num_byte_patches) + 1:
        raise ValueError(
            "NetMamba+ checkpoint positional embedding has an unexpected byte-token layout: "
            f"{tuple(pos_embed.shape)} with {num_byte_patches} byte patches"
        )

    def interpolate(tokens):
        return F.interpolate(
            tokens.transpose(1, 2),
            size=int(target_seq_len),
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

    resized = torch.cat(
        [interpolate(size_tokens), size_cls, interpolate(iat_tokens), iat_cls, byte_tokens],
        dim=1,
    )
    return resized


def official_model(args, n, size_key, device):
    # Keep the CPU reference smoke test independent of the optional fused-Mamba
    # dependencies (timm, causal-conv1d, mamba-ssm).
    from src.util.loader_model import get_model_classifier
    from src.util.lr_decay import param_groups_lrd

    root = Path(args.netmambaplus_root).resolve()
    src = root / "src"
    if not (src / "util" / "loader_model.py").is_file():
        raise FileNotFoundError(src / "util" / "loader_model.py")
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(src))

    cfg = SimpleNamespace(
        model="fuse3_mamba_classifier",
        nb_classes=n,
        drop_path=args.drop_path,
        num_packet=BYTE_PACKET_NUM,
        num_packet_byte=BYTES_PER_PACKET,
        stride_size=4,
        seq_len=args.seqlen,
        size_key=size_key,
    )
    model = get_model_classifier(cfg)
    ck = torch.load(
        args.checkpoint, map_location="cpu"
    )  # only load trusted official checkpoint
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError("official checkpoint should contain model state dict")
    state = dict(ck["model"])
    expected = model.state_dict()
    if "pos_embed" in state and state["pos_embed"].shape != expected["pos_embed"].shape:
        state["pos_embed"] = resize_fuse3_pos_embed(
            state["pos_embed"], args.seqlen, model.num_byte_patches
        )
    encoder = {}
    # Decoder size distinguishes released unsigned vs signed pretraining even though encoder shapes match
    decoder = state.get("size_decoder_pred.weight")
    if decoder is None:
        raise ValueError(
            "expected fuse3_mamba pre-training checkpoint with size decoder, not a downstream checkpoint"
        )

    expected_size = 1503 if size_key == "sizes" else 3003
    if decoder.shape != (expected_size, 256):
        raise ValueError(
            f"Checkpoint size decoder {tuple(decoder.shape)} incompatible with {size_key}; expected {(expected_size, 256)}"
        )

    for key, v in expected.items():
        if key.startswith("head."):
            continue
        if key not in state or state[key].shape != v.shape:
            raise ValueError(
                f"Checkpoint missing/incompatible: {key}; choose correct fuse3_mamba checkpoint"
            )
        encoder[key] = state[key]

    incompatible = model.load_state_dict(encoder, strict=False)
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != {
        k for k in expected if k.startswith("head.")
    }:
        raise RuntimeError(incompatible)

    model.to(device)

    def groups():
        p = param_groups_lrd(
            model,
            weight_decay=args.weight_decay,
            no_weight_decay_list=model.no_weight_decay(),
            layer_decay=args.layer_decay,
        )
        for g in p:
            g["lr"] = args.ft_lr * g["lr_scale"]
        return p

    return model, groups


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


def logits(model, b, s, t):
    return model(b, s, t)["logits"]


def run_episode(model, groups, initial, support, query, args, device):
    b, s, t, y, raw, size_key, tcp_mask = support
    qb, qs, qt, qy, query_raw, _, _ = query
    original_count = len(y)
    clean_b, clean_s, clean_t, clean_y = b, s, t, y
    weights = torch.ones(original_count, device=device)
    if query_raw is not None:
        raise ValueError("Evaluation queries must not carry FT augmentation metadata")
    if args.tcp_aug and raw is None:
        raise ValueError("FT augmentation requires raw support sequences")

    # Include restore, fresh head, optimizer construction, and all support-only updates
    model.zero_grad(set_to_none=True)
    sync(device)
    reset_peak(device)
    start = time.perf_counter()
    model.load_state_dict(initial, strict=True)
    nn.init.trunc_normal_(model.head.weight, std=2e-5)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)
    model.train()

    optimizer = torch.optim.AdamW(groups(), lr=args.ft_lr)
    micro = args.ft_batch_size
    ns = len(y)
    used_aug = torch.zeros(ns, device=device, dtype=torch.bool)
    if args.tcp_aug:
        sizes, times = support_views(
            raw[0], raw[1], tcp_mask.cpu().numpy(),
            s.detach().cpu().numpy(), t.detach().cpu().numpy(), size_key, args,
        )
        aug_s = torch.as_tensor(sizes, device=device, dtype=s.dtype)
        aug_t = torch.as_tensor(times, device=device, dtype=t.dtype)
    for step in range(args.ft_steps):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(ns, device=device)
        for sl in order.split(micro):
            ft_s, ft_t = s[sl], t[sl]
            if args.tcp_aug:
                use = tcp_mask[sl] & (torch.rand(len(sl), device=device) < args.aug_probability)
                view = torch.randint(args.ft_aug_variants, (len(sl),), device=device)
                ft_s = torch.where(use[:, None], aug_s[sl, view], ft_s)
                ft_t = torch.where(use[:, None], aug_t[sl, view], ft_t)
                used_aug[sl] |= use
            z = logits(model, b[sl], ft_s, ft_t)
            loss = (
                F.cross_entropy(
                    z, y[sl], reduction="none", label_smoothing=args.smoothing
                )
                .mul(weights[sl])
                .sum()
                / original_count
            )
            loss.backward()

        optimizer.step()

    model.zero_grad(set_to_none=True)
    del optimizer

    model.eval()
    sync(device)
    elapsed = (time.perf_counter() - start) * 1000
    mem = peak(device)
    reset_peak(device)
    start = time.perf_counter()
    with torch.no_grad():
        chunk = args.query_batch_size or len(qy)
        out = torch.cat(
            [
                logits(model, qb[i : i + chunk], qs[i : i + chunk], qt[i : i + chunk])
                for i in range(0, len(qy), chunk)
            ]
        )

    sync(device)
    q_ms = (time.perf_counter() - start) * 1000
    q_mem = peak(device)
    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite query logits")

    with torch.no_grad():
        support_out = torch.cat(
            [
                logits(
                    model,
                    clean_b[i : i + chunk],
                    clean_s[i : i + chunk],
                    clean_t[i : i + chunk],
                )
                for i in range(0, original_count, chunk)
            ]
        )
    support_acc = 100 * class_balanced_accuracy(support_out, clean_y).item()
    return {
        "accuracy_pct": 100 * class_balanced_accuracy(out, qy).item(),
        "micro_accuracy_pct": 100 * (out.argmax(1) == qy).float().mean().item(),
        "support_accuracy_pct": support_acc,
        "support_augmented_count": int(used_aug.sum().item()),
        "support_augmented_fraction": used_aug.float().mean().item(),
        "adaptation_ms": elapsed,
        "query_ms_per_episode": q_ms,
        "adaptation_peak_memory_gb": mem,
        "query_peak_memory_gb": q_mem,
    }


def summarize(rows, key, fn):
    values = [r[key] for r in rows if r[key] is not None]
    return float(fn(values)) if values else None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(data, args, model, groups, device):
    labels = parse_labels(args.labels) or sorted(set(data["labels"].tolist()))
    n = args.n_way or len(labels)
    if not 2 <= n <= min(8, len(labels)) or not set(labels) <= set(
        data["labels"].tolist()
    ):
        raise ValueError(f"Invalid N-way or requested labels: {labels}, N={n}")

    # Both pools contain original flows only. Aug views are generated inside
    # support fine-tuning; evaluation uses clean, disjoint query flows.
    k_by_class = getattr(args, "k_shot_by_class", None) or args.k_shot
    q_by_class = getattr(args, "q_query_by_class", None) or args.q_query
    required_by_class = {
        c: count_for_class(k_by_class, c) + count_for_class(q_by_class, c)
        for c in labels
    }
    small = {
        c: {
            "available": int(np.sum(data["labels"] == c)),
            "required": required_by_class[c],
        }
        for c in labels
        if np.sum(data["labels"] == c) < required_by_class[c]
    }
    if small:
        raise ValueError(f"Insufficient classwise base-flow capacity: {small}")
    if data["aug_sizes"].shape[1] != 0:
        raise ValueError("Validation/Test episodes must use clean, unaugmented inputs")
    if not args.disjoint:
        raise ValueError("Support/Query overlap is disabled; use --disjoint")

    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows = []
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "episodes.csv").open("w", newline="") as file:
        writer = None
        for i in range(-args.warmup, args.eval_episodes):
            # Deterministic, identical base episodes across Aug arms and independent of warm-up
            phase = 0 if i < 0 else 1
            idx = i + args.warmup if i < 0 else i
            rng = np.random.default_rng(
                np.random.SeedSequence([args.eval_seed, phase, idx])
            )
            si, sy, qi, qy, classes = make_episode(
                data, labels, n, k_by_class, q_by_class, rng, args.disjoint
            )
            seed = int(
                np.random.SeedSequence([args.seed, phase, idx]).generate_state(1)[0]
            )
            seed_all(seed)
            support = tensors(data, si, sy, device, include_aug=args.tcp_aug)
            query = tensors(data, qi, qy, device, include_aug=False)
            row = run_episode(model, groups, initial, support, query, args, device)

            if i >= 0:
                row.update(
                    episode=i,
                    global_classes=" ".join(map(str, classes)),
                    support_indices=" ".join(map(str, si)),
                    query_indices=" ".join(map(str, qi)),
                    support_ids=" ".join(map(str, data["ids"][si])),
                    query_ids=" ".join(map(str, data["ids"][qi])),
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                rows.append(row)
                if (i + 1) % args.log_every == 0 or i + 1 == args.eval_episodes:
                    print(
                        f"Episode {i + 1}: mean accuracy={summarize(rows, 'accuracy_pct', np.mean):.3f}%",
                        flush=True,
                    )

    acc = summarize(rows, "accuracy_pct", np.mean)
    std = (
        summarize(rows, "accuracy_pct", lambda a: np.std(a, ddof=1))
        if len(rows) > 1
        else None
    )
    adapt = summarize(rows, "adaptation_ms", np.mean)
    query = summarize(rows, "query_ms_per_episode", np.mean)
    ap = summarize(rows, "adaptation_peak_memory_gb", max)
    qp = summarize(rows, "query_peak_memory_gb", max)
    ep = max(ap, qp) if ap is not None and qp is not None else None
    ft_gpu_h = (
        sum(r["adaptation_ms"] for r in rows) / 3.6e6 if device.type == "cuda" else None
    )
    target = sum(p.numel() for p in model.parameters())
    head = sum(p.numel() for p in model.head.parameters())
    results = dict(
        method="NetMamba+",
        input_features=list(data["meta"].get("input_features", [])),
        sequence_source_features=list(
            data["meta"].get("sequence_source_features", [])
        ),
        dataset=args.dataset,
        n_way=n,
        k_shot=args.k_shot,
        q_query=args.q_query,
        requested_k_shot=(getattr(args, "episode_plan", None) or {}).get(
            "requested_k_shot", args.k_shot
        ),
        effective_k_shot=(
            min(args.k_shot_by_class.values())
            if getattr(args, "k_shot_by_class", None)
            else args.k_shot
        ),
        k_shot_by_class=(
            {str(k): int(v) for k, v in args.k_shot_by_class.items()}
            if getattr(args, "k_shot_by_class", None)
            else None
        ),
        requested_q_query=(getattr(args, "episode_plan", None) or {}).get(
            "requested_q_query", args.q_query
        ),
        effective_q_query=(
            min(args.q_query_by_class.values())
            if getattr(args, "q_query_by_class", None)
            else args.q_query
        ),
        q_query_by_class=(
            {str(k): int(v) for k, v in args.q_query_by_class.items()}
            if getattr(args, "q_query_by_class", None)
            else None
        ),
        episode_plan=getattr(args, "episode_plan", None),
        tcp_aug=bool(args.tcp_aug),
        train_tcp_aug=bool(args.tcp_aug),  # support-set fine-tuning only
        pretrain_tcp_aug=None,  # external official checkpoint
        ft_tcp_aug=bool(args.tcp_aug),
        ft_aug_variants=args.ft_aug_variants if args.tcp_aug else 0,
        test_ft_support_augmented=bool(args.tcp_aug),
        validation_ft_support_augmented=bool(args.tcp_aug and args.val_episodes),
        support_accuracy_uses_clean_inputs=True,
        test_tcp_aug=False,
        test_augmented_samples=0,
        test_support_augmented=False,
        test_query_augmented=False,
        support_augmented_views=int(data["meta"].get("support_augmented_samples", 0)),
        support_aug_probability=args.aug_probability if args.tcp_aug else 0.0,
        mean_support_augmented_per_episode=summarize(
            rows, "support_augmented_count", np.mean
        ),
        augmentation_protocol=("support_ft_sequence_views_clean_query" if args.tcp_aug
                               else "disabled_clean_support_clean_query_pretrained_checkpoint"),
        include_udp=bool(data["meta"].get("include_udp", False)),
        seq_len=args.seqlen,
        pcap_flow_mode=data["meta"].get("pcap_flow_mode", "darkflow"),
        pcap_backend=data["meta"].get("pcap_backend", "unknown"),
        sequence_source=data["meta"].get("sequence_source", "unknown"),
        idle_timeout=data["meta"].get("idle_timeout"),
        active_timeout=data["meta"].get("active_timeout"),
        deduplicate=data["meta"].get("deduplicate", True),
        protocol_counts=data["meta"].get("protocol_counts", {}),
        meta_model_params_m=None,
        target_params_m=target / 1e6,
        encoder_params_m=(target - head) / 1e6,
        head_params_m=head / 1e6,
        gpu_hours=ft_gpu_h if args.gpu_hours_scope == "adaptation" else None,
        offline_pretrain_gpu_hours=None,
        additional_pretraining_gpu_hours=0 if device.type == "cuda" else None,
        adaptation_gpu_hours=ft_gpu_h,
        accuracy_pct=acc,
        micro_accuracy_pct=summarize(rows, "micro_accuracy_pct", np.mean),
        support_accuracy_pct=summarize(rows, "support_accuracy_pct", np.mean),
        support_minus_query_accuracy_pct=summarize(
            rows, "support_accuracy_pct", np.mean
        )
        - acc,
        adaptation_validation=getattr(args, "adaptation_validation", None),
        episode_accuracy_std_pct=std,
        accuracy_ci95_halfwidth=1.96 * std / math.sqrt(len(rows))
        if std is not None
        else None,
        adaptation_ms=adapt,
        query_ms_per_episode=query,
        train_peak_memory_gb=None,
        adaptation_peak_memory_gb=ap,
        query_peak_memory_gb=qp,
        eval_peak_memory_gb=ep,
        peak_memory_gb={"offline": None, "adaptation": ap, "evaluation": ep}[
            args.peak_scope
        ],
        adaptation_p50_ms=summarize(rows, "adaptation_ms", np.median),
        adaptation_p95_ms=summarize(
            rows, "adaptation_ms", lambda x: np.percentile(x, 95)
        ),
        query_p50_ms=summarize(rows, "query_ms_per_episode", np.median),
        query_p95_ms=summarize(
            rows, "query_ms_per_episode", lambda x: np.percentile(x, 95)
        ),
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        cache_sha256=sha(args.cache) if args.cache else None,
        checkpoint_sha256=sha(args.checkpoint) if args.checkpoint else None,
        cache_metadata=data["meta"],
        split_protocol=data["meta"].get("split_protocol", "synthetic_reference"),
        evaluation_pool=data["meta"].get("pool"),
        split_manifest_sha256=data["meta"].get("split_manifest_sha256"),
        split_cache_key=data["meta"].get("cache_key"),
        train_fraction=data["meta"].get("train_fraction"),
        split_seed=data["meta"].get("split_seed"),
        train_flow_counts=data["meta"].get("train_flow_counts"),
        test_flow_counts=data["meta"].get("test_flow_counts"),
        config=vars(args),
        sampling_protocol="disjoint"
        if args.disjoint
        else "independent_without_replacement",
    )
    (outdir / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )

    def fmt(x):
        return "N/A" if x is None else f"{x:.4f}"

    keys = [
        "meta_model_params_m",
        "target_params_m",
        "gpu_hours",
        "adaptation_ms",
        "query_ms_per_episode",
        "peak_memory_gb",
    ]
    (outdir / "efficiency_row.tex").write_text(
        "NetMamba+ \\cite{wang2026netmamba} & "
        + " & ".join(fmt(results[k]) for k in keys)
        + " \\\\ \n"
    )
    (outdir / "accuracy_cell.tex").write_text(f"{acc:.2f}\n")
    print(json.dumps({k: results[k] for k in ["accuracy_pct"] + keys}, indent=2))

    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netmambaplus-root", default=str(Path(__file__).resolve().parent))
    p.add_argument(
        "--dataset", default="sc", choices=["cicdarknet", "tcub", "safesurf2025", "sc"]
    )
    p.add_argument("--seqlen", "--seq-len", dest="seqlen", type=int, default=DEFAULT_SEQLEN)
    p.add_argument("--cache")
    p.add_argument(
        "--validation-cache",
        help="Separately prepared --pool train cache for adaptation-step selection",
    )
    p.add_argument(
        "--capacity-val-fraction",
        type=float,
        default=0.1,
        help="Fraction of outer Train reserved for disjoint adaptation validation",
    )
    p.add_argument("--val-episodes", type=int, default=16)
    p.add_argument(
        "--train-fraction", type=float, help="Expected preparation split, if provided"
    )
    p.add_argument(
        "--split-seed", type=int, help="Expected preparation split seed, if provided"
    )
    p.add_argument("--checkpoint")
    p.add_argument("--output-dir", default="./results/netmambaplus")
    p.add_argument("--output-dir-exact", action="store_true", help="Use a fresh exact run directory (launcher use)")
    p.add_argument("--labels")
    p.add_argument("--n-way", type=int)
    p.add_argument("--k-shot", type=int, default=10)
    p.add_argument(
        "--adaptive-query",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt K/Q independently per class to fit disjoint original-flow pools.",
    )
    p.add_argument("--q-query", type=int, default=15)
    p.add_argument(
        "--disjoint",
        action="store_true",
        default=True,
        help="Require distinct original Flow IDs for Support and Query (always enabled)",
    )
    p.add_argument(
        "--tcp-aug",
        action="store_true",
        help="Augment TCP support size/IAT views during fine-tuning only",
    )
    p.add_argument(
        "--aug-probability",
        type=float,
        default=0.5,
        help="Probability of selecting a TCP support augmented view per FT step",
    )
    p.add_argument("--ft-aug-variants", type=int, default=2)
    for flag in ("nagle", "shift", "loss"):
        p.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ft-steps", type=int, default=20)
    p.add_argument("--ft-batch-size", type=int, default=16)
    p.add_argument("--query-batch-size", type=int, default=0)
    p.add_argument("--ft-lr", type=float, default=5e-4)
    p.add_argument("--layer-decay", type=float, default=0.75)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval-seed", type=int, default=2027)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--gpu-hours-scope", choices=["offline", "adaptation"], default="offline"
    )
    p.add_argument(
        "--peak-scope",
        choices=["offline", "adaptation", "evaluation"],
        default="offline",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="CPU synthetic reference only, no real Mamba",
    )
    a = p.parse_args()
    if not 16 <= a.seqlen <= 1024:
        p.error("--seqlen must be in [16, 1024]")
    seed_all(a.seed)
    if (
        min(
            a.k_shot,
            a.q_query,
            a.ft_steps,
            a.ft_batch_size,
            a.eval_episodes,
            a.log_every,
        )
        < 1
        or a.query_batch_size < 0
        or a.warmup < 0
        or not 1 <= a.ft_aug_variants <= 4
        or not 0 <= a.aug_probability <= 1
        or not 0 <= a.capacity_val_fraction < 1
        or a.ft_lr <= 0
    ):
        p.error("invalid experiment settings")
    if a.val_episodes and not a.capacity_val_fraction:
        p.error("Adaptation validation requires a positive validation fraction")
    if a.smoke_test:
        import tempfile

        torch.set_num_threads(1)
        a.device = "cpu"
        a.k_shot = 2
        a.q_query = 2
        a.ft_steps = 2
        a.eval_episodes = 2
        a.warmup = 1
        a.log_every = 1
        labels = [0, 1, 2, 3, 5, 6, 7]
        a.n_way = 7
        rng = np.random.default_rng(2)
        m = len(labels) * 5
        raw = np.zeros((m, 15, a.seqlen), dtype=np.float64)
        raw[:, 0] = 1
        raw[:, 1] = rng.integers(80, 300, (m, a.seqlen))
        raw[:, 2] = np.arange(a.seqlen) * 1000
        raw[:, 8] = 1
        from hypertor.aug.tcp.netmambaplus import native_sequence_from_raw
        encoded = [native_sequence_from_raw(row, "sizes", seq_len=a.seqlen) for row in raw]
        data = {
            "raw_sequence": raw,
            "tcp_headers": np.full((m, a.seqlen), 40, dtype=np.uint8),
            "labels": np.repeat(labels, 5),
            "ids": np.asarray([f"synthetic:{i}" for i in range(m)]),
            "bytes": rng.integers(0, 256, (m, BYTE_LEN), dtype=np.uint8),
            "sizes": np.stack([row[0] for row in encoded]),
            "intervals": np.stack([row[1] for row in encoded]),
            "aug_sizes": np.empty((m, 0, a.seqlen), dtype="f"),
            "aug_intervals": np.empty((m, 0, a.seqlen), dtype="f"),
            "protocols": np.asarray([6] * m, dtype=np.uint8),
            "meta": {
                "schema": CACHE_SCHEMA,
                "pool": "test",
                "split_protocol": "synthetic_reference",
                "aug_variants": 0,
                "test_augmented_samples": 0,
                "support_augmented_samples": 0,
                "augmentation_protocol": "disabled_clean_support_clean_query",
                "byte_backend": "darkflow",
                "byte_source": "darkflow_frame_decoder",
                "byte_encoding": BYTE_ENCODING,
                "byte_debias": "none",
                "pcap_flow_mode": "darkflow",
                "sequence_source": "darkflow_native_flow",
                "effective_capture_modes": [
                    {
                        "path": "synthetic",
                        "parser_backend": "darkflow",
                        "flow_mode": "darkflow",
                        "fallback_reason": None,
                    }
                ],
                "size_key": "sizes",
                "seq_len": a.seqlen,
            },
        }

        class Ref(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.Linear(3, 7, bias=False)

            def forward(self, b, s, t):
                return {
                    "logits": self.head(
                        torch.stack([b.mean((1, 2, 3)), s.mean(1) / 1500, t.mean(1)], 1)
                    )
                }

        model = Ref()
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as d:
            a.output_dir = str(Path(d) / "clean")
            result = evaluate(
                data, a, model, lambda: [{"params": model.parameters()}], device
            )
            assert result["target_params_m"] == 21 / 1e6 and result["gpu_hours"] is None
        print("CPU reference smoke test passed (not official Mamba)")
        return

    a.output_dir = str(resolve_output_dir(a.output_dir, exact=a.output_dir_exact))
    start_experiment(
        a.output_dir,
        method="NetMambaPlus",
        dataset=a.dataset,
        config=vars(a),
        model_input={
            "feature_names": [
                "native_packet_bytes",
                "signed_packet_size_sequence",
                "packet_inter_arrival_time_sequence",
            ],
            "representation": "fused3_multimodal_byte_size_iat",
            "byte_length": BYTE_LEN,
            "byte_packet_count": BYTE_PACKET_NUM,
            "header_bytes_per_packet": HEADER_BYTES,
            "payload_bytes_per_packet": PAYLOAD_BYTES,
            "byte_encoding": BYTE_ENCODING,
            "sequence_length": a.seqlen,
            "sequence_features": ["sizes", "intervals"],
        },
    )

    if not a.cache or not a.checkpoint:
        p.error("--cache and --checkpoint required")

    device = torch.device(a.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        p.error(
            "official fused Mamba requires working CUDA; use --smoke-test for CPU reference"
        )
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    data = load_data(a.cache, expected_seqlen=a.seqlen)
    if data["meta"]["dataset"] != a.dataset:
        raise ValueError("cache dataset does not match --dataset")
    if (
        a.train_fraction is not None
        and a.train_fraction != data["meta"]["train_fraction"]
    ):
        raise ValueError("cache train_fraction mismatch")
    if a.split_seed is not None and a.split_seed != data["meta"]["split_seed"]:
        raise ValueError("cache split_seed mismatch")

    expected_min_test = required_test_flows(
        a.k_shot, a.q_query, adaptive_k=a.adaptive_query
    )
    if data["meta"].get("minimum_test_flows") != expected_min_test:
        raise ValueError(
            "cache minimum Test capacity does not match adaptive K/Q mode; "
            "rerun prepare_netmambaplus_tor.py for this shot setting"
        )

    labels = parse_labels(a.labels) or sorted(set(data["labels"].tolist()))
    n = a.n_way or len(labels)
    if not 2 <= n <= min(8, len(labels)) or not set(labels) <= set(
        data["labels"].tolist()
    ):
        raise ValueError("invalid labels / n-way")

    if a.adaptive_query:
        manifest = data["meta"]["split_manifest"]
        if a.train_fraction is None:
            a.train_fraction = data["meta"]["train_fraction"]
        apply_adaptive_query(
            a,
            {c: len(manifest["train"].get(str(c), [])) for c in labels},
            {c: int(np.sum(data["labels"] == c)) for c in labels},
            val_fraction=a.capacity_val_fraction,
        )

    model, groups = official_model(a, n, data["meta"]["size_key"], device)
    validation_metadata = None
    validation_flow_counts = None
    if a.val_episodes < 0:
        raise ValueError("--val-episodes must be nonnegative")
    if a.val_episodes:
        if not a.validation_cache:
            p.error(
                "--validation-cache is required (or explicitly use --val-episodes 0)"
            )
        val = load_data(a.validation_cache, pool="train", expected_seqlen=a.seqlen)
        validation_metadata = compact_cache_metadata(val["meta"])
        if val["meta"]["split_manifest_sha256"] != data["meta"][
            "split_manifest_sha256"
        ] or set(val["ids"]) & set(data["ids"]):
            raise ValueError(
                "Validation and Test must be disjoint parts of the same split"
            )
        for key in ("dataset", "size_key", "aug_variants", "byte_debias", "tcp_config"):
            if val["meta"][key] != data["meta"][key]:
                raise ValueError(f"Validation cache representation mismatch: {key}")

        k_by_class = getattr(a, "k_shot_by_class", None) or a.k_shot
        q_by_class = getattr(a, "q_query_by_class", None) or a.q_query
        from hypertor.core.baseline_validation import validation_indices
        chosen = []
        for c in labels:
            rows = np.flatnonzero(val["labels"] == c)
            required = count_for_class(k_by_class, c) + count_for_class(q_by_class, c)
            _, vi = validation_indices(len(rows), c, a.capacity_val_fraction, a.split_seed if a.split_seed is not None else val["meta"]["split_seed"], required)
            chosen.extend(rows[vi])
        val = {k: v[chosen] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(val["labels"]) else v for k, v in val.items()}
        validation_flow_counts = {str(c): int(np.sum(val["labels"] == c)) for c in labels}
        print("[ADAPTATION VALIDATION COUNTS]", validation_flow_counts)
        if any(
            np.sum(val["labels"] == c)
            < count_for_class(k_by_class, c) + count_for_class(q_by_class, c)
            for c in labels
        ):
            raise ValueError(
                "Insufficient outer Train flows for classwise adaptation validation"
            )

        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        scores = []
        for steps in sorted(
            {max(1, a.ft_steps // 4), max(1, a.ft_steps // 2), a.ft_steps}
        ):
            opts = copy.copy(a)
            opts.ft_steps = steps
            acc = []
            for i in range(a.val_episodes):
                rng = np.random.default_rng(
                    np.random.SeedSequence([a.eval_seed, 371, i])
                )
                si, sy, qi, qy, _ = make_episode(
                    val, labels, n, k_by_class, q_by_class, rng
                )
                seed_all(a.seed + 371 + i)
                row = run_episode(
                    model,
                    groups,
                    initial,
                    tensors(val, si, sy, device, include_aug=opts.tcp_aug),
                    tensors(val, qi, qy, device),
                    opts,
                    device,
                )
                acc.append(row["accuracy_pct"])

            scores.append(dict(steps=steps, accuracy_pct=float(np.mean(acc))))

        if not all(np.isfinite(row["accuracy_pct"]) for row in scores):
            raise FloatingPointError("Non-finite validation accuracy")
        best = max(scores, key=lambda row: (row["accuracy_pct"], -row["steps"]))
        a.adaptation_validation = dict(
            selected_ft_steps=best["steps"],
            validation_accuracy_pct=best["accuracy_pct"],
            candidates=scores,
        )
        a.ft_steps = best["steps"]
        model.load_state_dict(initial, strict=True)

    cache_metadata = compact_cache_metadata(data["meta"])
    update_experiment_data(
        a.output_dir,
        {
            "cache_path": str(Path(a.cache).expanduser().resolve()),
            "cache_sha256": sha(a.cache),
            "validation_cache_path": (
                str(Path(a.validation_cache).expanduser().resolve())
                if a.validation_cache
                else None
            ),
            "validation_cache_sha256": (
                sha(a.validation_cache) if a.validation_cache else None
            ),
            "checkpoint_path": str(Path(a.checkpoint).expanduser().resolve()),
            "checkpoint_sha256": sha(a.checkpoint),
            "cache_metadata": cache_metadata,
            "validation_cache_metadata": validation_metadata,
            "validation_flow_counts": validation_flow_counts,
            "test_flow_counts": {
                str(c): int(np.sum(data["labels"] == c)) for c in labels
            },
            "labels": labels,
            "n_way": n,
            "episode_plan": getattr(a, "episode_plan", None),
        },
    )
    evaluate(data, a, model, groups, device)
    finish_experiment(a.output_dir)


if __name__ == "__main__":
    main()
