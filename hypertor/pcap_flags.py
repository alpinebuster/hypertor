"""Flags for direct PCAP loading."""

from absl import flags

FLAGS = flags.FLAGS

if "data_pcap_dir" not in FLAGS:
    flags.DEFINE_string(
        "data_pcap_dir", "", "Raw PCAP directory; empty keeps legacy .npy loading."
    )
flags.DEFINE_bool(
    "pcap_recursive",
    False,
    "Recursively scan PCAP directories; default is root files only.",
)
flags.DEFINE_integer(
    "pcap_packet_limit",
    256,
    "Cache at most this many original packets per flow (TCP or UDP); >= target_seq_len.",
)
flags.DEFINE_float(
    "pcap_idle_timeout",
    30.0,
    "Flow idle timeout in seconds; applies to TCP and UDP. Zero disables idle splitting.",
)
flags.DEFINE_bool(
    "include_udp",
    False,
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


def options() -> dict:
    return {
        "recursive": FLAGS.pcap_recursive,
        "packet_limit": FLAGS.pcap_packet_limit,
        "idle_timeout": FLAGS.pcap_idle_timeout,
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
    "Evaluation auxiliary PCAP directory; empty means labeled-only evaluation.",
)
flags.DEFINE_string(
    "unlabeled_pcap_label_map",
    "",
    "Optional label-map JSON for training auxiliary PCAPs.",
)
flags.DEFINE_string(
    "test_unlabeled_pcap_label_map",
    "",
    "Optional label-map JSON for evaluation auxiliary PCAPs.",
)
