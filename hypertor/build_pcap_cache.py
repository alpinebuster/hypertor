"""Optional cache-only verification; training builds the same cache automatically."""

from absl import app, flags, logging

from hypertor import common_flags  # noqa: F401; registers standard flags
from hypertor import aug_flags  # noqa: F401; registers TCP augmentation flags
from hypertor import pcap_flags
from hypertor.aug.tcp import tor
from hypertor.core.common_ht import DatasetConfig
from hypertor.sequence_config import resolve_sequence_length
from hypertor.core.pcap_cache import (
    CLASS_NAMES,
    UNLABELED_ID,
    load_pcap_dataset,
    load_unlabeled_pcap_dataset,
)

FLAGS = flags.FLAGS


def main(argv):
    if len(argv) > 1:
        raise app.UsageError("No positional arguments are accepted")
    if not FLAGS.data_pcap_dir:
        raise app.UsageError("--data_pcap_dir is required")
    if FLAGS.use_unlabeled:
        if FLAGS.train_dataset.split(":", 1)[0].lower() not in {"sc", "self-built"}:
            raise app.UsageError("Auxiliary PCAP cache is supported only for SC")
        if not FLAGS.data_unlabeled_pcap_dir:
            raise app.UsageError(
                "`--data_unlabeled_pcap_dir` is required with `--use_unlabeled`"
            )
        if FLAGS.test_unlabeled_pcap_dir or FLAGS.test_unlabeled_pcap_label_map:
            raise app.UsageError(
                "Test-time auxiliary flows are disabled; only the Train auxiliary pool is cached"
            )
    elif FLAGS.test_unlabeled_pcap_dir or FLAGS.test_unlabeled_pcap_label_map:
        raise app.UsageError(
            "Test-time auxiliary flows are disabled; only Train auxiliary PCAPs may be cached"
        )
    elif FLAGS.data_unlabeled_pcap_dir:
        raise app.UsageError("Pass `--use_unlabeled` to build auxiliary PCAP caches")

    config = DatasetConfig(
        dataset_name=FLAGS.train_dataset.split(":", 1)[0],
        pcap_path=FLAGS.data_pcap_dir,
        cache_path=FLAGS.data_numpy_dir,
        pcap_options=pcap_flags.options(),
        tcp_aug_config=tor.make_tcp_augmentation_config(),
        num_samples_per_label=FLAGS.samples_per_label,
        shuffle_labels_seed=0,
    )
    configured_shape = tuple(map(int, FLAGS.flows_shape))
    flows_shape = (
        configured_shape[0],
        resolve_sequence_length(
            FLAGS.seqlen, FLAGS.flows_shape, FLAGS.tcpsim_target_seq_len
        ),
    )
    augmentation_enabled = any(
        getattr(config.tcp_aug_config, name)
        for name in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    )
    view_count = FLAGS.simulation_views_per_flow if augmentation_enabled else 1
    if not 1 <= view_count <= 4:
        raise ValueError("--simulation_views_per_flow must be in [1, 4]")
    for view_index in range(view_count):
        data = load_pcap_dataset(
            config, flows_shape, augmentation_view_index=view_index
        )
        for label, array in sorted(data.items()):
            logging.info(
                "view=%d label=%d class=%s shape=%s dtype=%s",
                view_index,
                label,
                CLASS_NAMES[label],
                array.shape,
                array.dtype,
            )
        del data, array  # Release labeled arrays before loading auxiliary pools

    if FLAGS.use_unlabeled:
        pool = load_unlabeled_pcap_dataset(
            config,
            FLAGS.data_unlabeled_pcap_dir,
            flows_shape,
            label_map=FLAGS.unlabeled_pcap_label_map,
        )
        logging.info(
            "role=train label=%d class=Unlabeled shape=%s dtype=%s",
            UNLABELED_ID,
            pool.shape,
            pool.dtype,
        )
        del pool


if __name__ == "__main__":
    """
    python -m hypertor.build_pcap_cache \
        --train_dataset=safesurf2025 \
        --data_pcap_dir=./data/_traces/_raw/SafeSurf-Darknet-2025/Tor \
        --data_numpy_dir=./data/safesurf2025/cache \
        --pcap_backend=darkflow \
        --pcap_idle_timeout=30 \
        --pcap_deduplicate=true \
        --include_udp=false \
        --pcap_label_map=./label_map.json \
        --samples_per_label=0 \
        --newold_flows=1 \
        --seqlen=32 \
        --flows_shape=3,32 \
        --tcpsim_target_seq_len=32 \
        --drop_seq_len=5 \
        --nosimulate_nagle \
        --nosimulate_packet_shift \
        --nosimulate_packet_loss \
        --nosimulate_packet_duplication \
        --simulation_seeds=2026,2026 \
        --simulation_samples_perclass=0
    """
    app.run(main)
