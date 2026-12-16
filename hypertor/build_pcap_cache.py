"""Optional cache-only verification; training builds the same cache automatically."""

from absl import app, flags, logging
from hypertor import common_flags  # noqa: F401; registers standard flags
from hypertor import aug_flags  # noqa: F401; registers TCP augmentation flags
from hypertor import pcap_flags
from hypertor.aug.tcp import tor
from hypertor.core.common_ht import DatasetConfig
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
    elif FLAGS.data_unlabeled_pcap_dir or FLAGS.test_unlabeled_pcap_dir:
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
    flows_shape = tuple(map(int, FLAGS.flows_shape))
    data = load_pcap_dataset(config, flows_shape)
    for label, array in sorted(data.items()):
        logging.info(
            "label=%d class=%s shape=%s dtype=%s",
            label,
            CLASS_NAMES[label],
            array.shape,
            array.dtype,
        )
    del data, array  # Release labeled arrays before loading auxiliary pools

    if FLAGS.use_unlabeled:
        for role, path, label_map in (
            ("train", FLAGS.data_unlabeled_pcap_dir, FLAGS.unlabeled_pcap_label_map),
            (
                "test",
                FLAGS.test_unlabeled_pcap_dir,
                FLAGS.test_unlabeled_pcap_label_map,
            ),
        ):
            if not path:
                continue

            pool = load_unlabeled_pcap_dataset(
                config, path, flows_shape, label_map=label_map
            )
            logging.info(
                "role=%s label=%d class=Unlabeled shape=%s dtype=%s",
                role,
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
        --pcap_idle_timeout=30 \
        --pcap_label_map=./label_map.json \
        --samples_per_label=100 \
        --newold_flows=1 \
        --flows_shape=15,30 \
        --tcpsim_target_seq_len=30 \
        --drop_seq_len=5 \
        --nosimulate_nagle \
        --nosimulate_packet_shift \
        --nosimulate_packet_loss \
        --nosimulate_packet_duplication \
        --simulation_seeds=2000,2026 \
        --simulation_samples_perclass=20 \
        --include_udp=false

    python -m hypertor.build_pcap_cache \
        --train_dataset=sc \
        --data_pcap_dir=./data/_traces/_raw/SC/TOR \
        --data_numpy_dir=./data/sc/cache \
        --pcap_idle_timeout=30 \
        --pcap_label_map=./label_map.json \
        --samples_per_label=100 \
        --newold_flows=1 \
        --flows_shape=15,30 \
        --tcpsim_target_seq_len=30 \
        --drop_seq_len=5 \
        --nosimulate_nagle \
        --nosimulate_packet_shift \
        --nosimulate_packet_loss \
        --nosimulate_packet_duplication \
        --simulation_seeds=2000,2026 \
        --simulation_samples_perclass=20 \
        --include_udp=false \
        --use_unlabeled=True \
        --data_unlabeled_pcap_dir=./data/_traces/_raw/SC/fp_guided_selection
    """
    app.run(main)
