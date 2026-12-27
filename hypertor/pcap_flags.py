"""Flags for direct PCAP loading."""

from absl import flags

from hypertor.sequence_config import resolve_sequence_length

FLAGS = flags.FLAGS

if "data_pcap_dir" not in FLAGS:
    flags.DEFINE_string(
        "data_pcap_dir", "", "Raw PCAP directory; empty keeps legacy .npy loading."
    )
flags.DEFINE_bool(
    "pcap_recursive",
    True,
    "Recursively scan PCAP directories so nested Eligible captures are included.",
)
flags.DEFINE_integer(
    "pcap_packet_limit",
    0,
    "Cache at most this many original packets per flow; 0 auto-selects max(256, seqlen). Explicit values must be >= seqlen.",
)
flags.DEFINE_enum(
    "pcap_backend",
    "darkflow",
    ["darkflow", "scapy"],
    "DarkFlow Rust extraction (default), or explicit Scapy extraction.",
)
flags.DEFINE_enum(
    "pcap_fallback_backend",
    "scapy",
    ["none", "scapy"],
    "Fallback for per-capture DarkFlow format failures. DarkFlow requires a compatible binding.",
)
flags.DEFINE_float(
    "pcap_idle_timeout",
    30.0,
    "TCP/UDP/ICMP idle expiry in whole seconds (strict whole-second comparison; zero is not disabled).",
)
flags.DEFINE_integer("pcap_active_timeout", 120, "Maximum flow age in seconds (strict expiry).")
flags.DEFINE_bool(
    "include_udp",
    False,
    "Opt in to UDP and ICMPv4/v6 flows; default is TCP-only (suitable for Tor).",
)
flags.DEFINE_string(
    "pcap_label_map",
    "",
    "JSON mapping relative PCAP paths to class names/IDs; null skips a file.",
)
flags.DEFINE_bool(
    "pcap_strict_labels",
    True,
    "Fail on unrecognized filenames rather than silently assigning labels.",
)
flags.DEFINE_bool(
    "pcap_deduplicate",
    True,
    "Drop byte-identical PCAP copies after SHA-256 verification (default: true).",
)
flags.DEFINE_enum(
    "pcap_fingerprint",
    "stat",
    ["stat", "sha256"],
    "stat: fast size/mtime validation; sha256: read all source bytes every run.",
)
flags.DEFINE_integer(
    "pcap_sampling_seed", 2026, "Local RNG seed for selecting original flows per class."
)
flags.DEFINE_float("pcap_train_fraction", 0.0, "Original-flow training fraction; 0 keeps the legacy pool.")
flags.DEFINE_float(
    "pcap_val_fraction",
    0.1,
    "Fraction of outer Train reserved for clean validation; 0 disables.",
)
flags.DEFINE_bool("pcap_adaptive_query", True, "Adapt K and Q independently per class using eligible original-flow capacities; keep Support and Query source Flows disjoint.")
flags.DEFINE_integer("pcap_val_every", 250, "Validation interval in optimizer steps.")
flags.DEFINE_integer("pcap_val_episodes", 64, "Fixed validation episodes per check.")
flags.DEFINE_integer("pcap_split_seed", 2026, "Seed for the stratified original-flow split.")


def options() -> dict:
    # Keep the raw per-flow prefix long enough for the selected model input.
    # Zero means automatic; an explicitly undersized limit is a configuration
    # error rather than silently truncating model inputs.
    seqlen = resolve_sequence_length(
        FLAGS.seqlen,
        FLAGS.flows_shape,
        FLAGS.tcpsim_target_seq_len,
    )
    packet_limit = int(FLAGS.pcap_packet_limit)
    if packet_limit == 0:
        packet_limit = max(256, seqlen)
    if packet_limit < seqlen:
        raise ValueError(
            f"pcap_packet_limit={packet_limit} is smaller than seqlen={seqlen}"
        )
    if packet_limit > 1024:
        raise ValueError("pcap_packet_limit must be <= 1024")
    return {
        "recursive": FLAGS.pcap_recursive,
        "packet_limit": packet_limit,
        "idle_timeout": FLAGS.pcap_idle_timeout,
        "active_timeout": FLAGS.pcap_active_timeout,
        "parser_backend": FLAGS.pcap_backend,
        "fallback_backend": FLAGS.pcap_fallback_backend,
        "include_udp": FLAGS.include_udp,
        "label_map": FLAGS.pcap_label_map,
        "strict_labels": FLAGS.pcap_strict_labels,
        "deduplicate": FLAGS.pcap_deduplicate,
        "fingerprint": FLAGS.pcap_fingerprint,
        "sampling_seed": FLAGS.pcap_sampling_seed,
    }


flags.DEFINE_bool("use_unlabeled", False, "Enable unlabeled multi-flow context.")
flags.DEFINE_string("data_unlabeled_pcap_dir", "", "Training auxiliary PCAP directory.")
flags.DEFINE_string(
    "test_unlabeled_pcap_dir",
    "",
    "Deprecated and required to be empty: test episodes are labeled-only; auxiliary flows are Train/Validation-only.",
)
flags.DEFINE_string(
    "unlabeled_pcap_label_map",
    "",
    "Optional label-map JSON for training auxiliary PCAPs.",
)
flags.DEFINE_string(
    "test_unlabeled_pcap_label_map",
    "",
    "Deprecated and required to be empty: test episodes cannot load auxiliary PCAPs.",
)
