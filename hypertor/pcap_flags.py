"""Flags for direct PCAP loading."""

from absl import flags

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
    256,
    "Cache at most this many original packets per flow (TCP or UDP); >= target_seq_len.",
)
flags.DEFINE_enum(
    "pcap_flow_mode",
    "cicflowmeter",
    ["cicflowmeter", "legacy", "darkflow"],
    "CICFlowMeter, legacy HyperTor sessions, or native DarkFlow FlowTable (requires darkflow backend).",
)
flags.DEFINE_enum(
    "pcap_backend",
    "darkflow",
    ["darkflow", "scapy"],
    "DarkFlow Rust extraction (default), or explicit legacy Scapy decoder.",
)
flags.DEFINE_enum(
    "pcap_fallback_backend",
    "scapy",
    ["none", "scapy"],
    "Fallback for recognized DarkFlow container/linktype failures or an unavailable/incompatible DarkFlow binding.",
)
flags.DEFINE_float(
    "pcap_idle_timeout",
    240.0,
    "Idle expiry in seconds. Native DarkFlow requires whole seconds and uses its own strict timeout rule (zero is not disabled). Other modes: zero disables idle expiry, not CIC GC.",
)
flags.DEFINE_bool(
    "include_udp",
    True,
    "Include UDP flows alongside TCP flows when parsing raw PCAP files.",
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
    "Drop byte-identical PCAP copies after SHA-256 verification.",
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
    return {
        "recursive": FLAGS.pcap_recursive,
        "packet_limit": FLAGS.pcap_packet_limit,
        "idle_timeout": FLAGS.pcap_idle_timeout,
        "flow_mode": FLAGS.pcap_flow_mode,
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
