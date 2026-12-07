"""Optional cache-only verification; training builds the same cache automatically."""

from absl import app, flags, logging
from hypertor import common_flags  # noqa: F401; registers standard flags
from hypertor import aug_flags  # noqa: F401; registers TCP augmentation flags
from hypertor import pcap_flags
from hypertor.aug.tcp import tor
from hypertor.core.common_ht import DatasetConfig
from hypertor.core.pcap_cache import CLASS_NAMES, load_pcap_dataset

FLAGS = flags.FLAGS


def main(argv):
    if len(argv) > 1:
        raise app.UsageError("No positional arguments are accepted")
    if not FLAGS.data_pcap_dir:
        raise app.UsageError("--data_pcap_dir is required")
    config = DatasetConfig(
        dataset_name=FLAGS.train_dataset.split(":", 1)[0],
        pcap_path=FLAGS.data_pcap_dir,
        cache_path=FLAGS.data_numpy_dir,
        pcap_options=pcap_flags.options(),
        tcp_aug_config=tor.make_tcp_augmentation_config(),
        num_samples_per_label=FLAGS.num_samples_per_label,
        shuffle_labels_seed=0,
    )
    data = load_pcap_dataset(config, tuple(map(int, FLAGS.flows_shape)))
    for label, array in sorted(data.items()):
        logging.info(
            "label=%d class=%s shape=%s dtype=%s",
            label,
            CLASS_NAMES[label],
            array.shape,
            array.dtype,
        )


if __name__ == "__main__":
    """
    python -m hypertor.build_pcap_cache \
        --train_dataset=tcub \
        --data_pcap_dir=./data/_traces/_raw/darknet-dataset-2020/tor \
        --data_numpy_dir=./data/tcub/cache \
        --pcap_label_map=./label_map.json \
        --num_samples_per_label=100 \
        --num_newold_flows=1 \
        --flows_shape=15,30 \
        --tcpsim_target_seq_len=30 \
        --drop_seq_len=5 \
        --nosimulate_nagle \
        --nosimulate_packet_shift \
        --nosimulate_packet_loss \
        --nosimulate_packet_duplication \
        --simulation_seeds=2000,2026 \
        --simulation_samples_perclass=20
    """
    app.run(main)
