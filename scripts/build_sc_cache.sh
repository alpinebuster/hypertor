#!/usr/bin/env bash

# Usage: `nohup bash scripts/build_sc_cache.sh > build_sc_cache.log 2>&1 &`

set -euo pipefail

export CUDA_VISIBLE_DEVICES=""

SC_ROOT="./data/_traces/_raw/SC"
CACHE_DIR="./data/sc/cache"
COMMON_ARGS=(
    --train_dataset=sc
    --data_pcap_dir="${SC_ROOT}/TOR"
    --data_numpy_dir="${CACHE_DIR}"
    --pcap_label_map=./label_map.json
    --samples_per_label=100
    --newold_flows=1
    --flows_shape=15,30
    --tcpsim_target_seq_len=30
    --drop_seq_len=5
    --nosimulate_nagle
    --nosimulate_packet_shift
    --nosimulate_packet_loss
    --nosimulate_packet_duplication
    --simulation_seeds=2000,2026
    --simulation_samples_perclass=20
    --include_udp=false
)

SELECTIONS=(
    random_selection
    fp_guided_selection
    shuffled_fp_guided_selection
)
for selection in "${SELECTIONS[@]}"; do
    echo "========================================"
    echo "Building SC cache: ${selection}"
    echo "========================================"
    python -m hypertor.build_pcap_cache \
        "${COMMON_ARGS[@]}" \
        --use_unlabeled=True \
        --data_unlabeled_pcap_dir="${SC_ROOT}/${selection}"
done

echo "========================================"
echo "All SC PCAP caches completed."
echo "========================================"
