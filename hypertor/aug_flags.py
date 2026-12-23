"""Aug flags."""

from absl import flags


# Data Augmentation
flags.DEFINE_bool(
    "simulate_nagle",
    False,
    "Enable simulation of the Nagle algorithm, which aggregates small packets to reduce transmission overhead.",
)
# Retransmission-like duplicates are simulated separately from Nagle MSS segmentation.
flags.DEFINE_bool(
    "simulate_packet_duplication",
    False,
    "Enable simulation of packet duplication to test handling of duplicated packets.",
)
flags.DEFINE_bool(
    "simulate_packet_shift",
    False,
    "Enable simulation of packet reordering to evaluate system behavior under out-of-order delivery.",
)
flags.DEFINE_bool(
    "simulate_packet_loss",
    False,
    "Enable simulation of packet loss to assess system robustness in unreliable network conditions.",
)

flags.DEFINE_integer(
    "num_flows",
    1,
    "Number of flows.",
)
flags.DEFINE_integer(
    "tcpsim_target_seq_len",
    32,
    "Number of packets selected per TCP flow for sequence modeling.",
)
flags.DEFINE_integer(
    "drop_seq_len",
    5,
    "The minimal length for seq.",
)
flags.DEFINE_list(
    "simulation_seeds",
    ["2026", "2026"],
    "Inclusive seed range for TCP augmentation (default: one deterministic seed).",
)
flags.DEFINE_integer(
    "simulation_samples_perclass",
    0,
    "Distinct TCP source Flows to augment per class across all seeds; 0 means all eligible training TCP Flows.",
)
flags.DEFINE_integer(
    "simulation_views_per_flow",
    1,
    "Number of deterministic augmented views generated per selected TCP source Flow (1..4).",
)
