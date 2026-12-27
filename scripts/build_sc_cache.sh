#!/usr/bin/env bash

# Usage: `nohup bash scripts/build_sc_cache.sh > build_sc_cache.log 2>&1 &`

set -euo pipefail

export CUDA_VISIBLE_DEVICES=""

SC_ROOT="./data/_traces/_raw/SC"
CACHE_DIR="./data/sc/cache"
: "${SEQLEN:=32}"
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 ]]; then
    echo "SEQLEN must be an integer in 16..1024" >&2; exit 2
fi
: "${PCAP_PACKET_LIMIT:=$(( SEQLEN > 256 ? SEQLEN : 256 ))}"
if [[ ! "$SEQLEN" =~ ^[0-9]+$ || "$SEQLEN" -lt 16 || "$SEQLEN" -gt 1024 || ! "$PCAP_PACKET_LIMIT" =~ ^[0-9]+$ || "$PCAP_PACKET_LIMIT" -lt "$SEQLEN" || "$PCAP_PACKET_LIMIT" -gt 1024 ]]; then
    echo "Require 16 <= SEQLEN <= PCAP_PACKET_LIMIT <= 1024" >&2; exit 2
fi
COMMON_ARGS=(
    --train_dataset=sc
    --data_pcap_dir="${SC_ROOT}/TOR"
    --data_numpy_dir="${CACHE_DIR}"
    --pcap_label_map=./label_map.json
    --samples_per_label=0
    --newold_flows=1
    --seqlen="${SEQLEN}"
    --flows_shape="3,${SEQLEN}"
    --tcpsim_target_seq_len="${SEQLEN}"
    --pcap_packet_limit="${PCAP_PACKET_LIMIT}"
    --drop_seq_len=5
    --nosimulate_nagle
    --nosimulate_packet_shift
    --nosimulate_packet_loss
    --nosimulate_packet_duplication
    --simulation_seeds=2026,2026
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
