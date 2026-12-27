# PCAP backends and flow identity

Only two backend choices are supported: `darkflow` (default) and `scapy`.
The single flow contract is recorded as `darkflow` in metadata; it is
not a selectable mode.
DarkFlow's native flow lifecycle is the reference for this contract.

## Usage

HyperTor ABSl flags: `--pcap_backend=darkflow` or `--pcap_backend=scapy`.
Experiment runner: `python scripts/run_experiments.py --datasets sc
--pcap-backend darkflow --dry-run` (use one line). Comparison and supervised
shell launchers accept `PCAP_BACKEND=darkflow` or `PCAP_BACKEND=scapy`.
All sequence models, including NetMamba+, honor this choice. Byte-only
NetMamba always uses Scapy and has no backend flag.
There is no independent flow-mode flag.

For DarkFlow, install the native FlowReader binding into the CPython 3.11+
environment used to prepare sequence features:

```sh
./scripts/install_darkflow_binding.sh
PYTHON=/absolute/path/to/model/python ./scripts/install_darkflow_binding.sh
```

NetMamba keeps Python 3.10.13 and does not use the binding. NetMamba+ byte
replay uses Scapy directly; its model environment needs no binding.

## Shared flow lifecycle

- One capture owns one independent flow table. A bidirectional key includes
  IP version, protocol and both IP/port endpoints. The binding admits TCP,
  UDP, ICMPv4 and ICMPv6, matching the protocols decoded by RustiFlow's
  shared `PacketFeatures`/`FlowTable`. UDP is enabled by default; disable it
  explicitly with `--include_udp=false` (HyperTor) or `--no-include-udp`
  (experiment adapters). ICMP has zero transport ports and remains isolated
  by IP version, protocol and endpoint pair. Different protocols cannot merge.
- Identity is the first capture record ordinal, local to its source-specific
  raw SQLite file. The same endpoint tuple can produce several independent flows.
  A SYN or SYN-ACK, even with a different sequence number, does not split a
  live tuple. RST or both FINs acknowledged closes the flow. After any export,
  the next packet of that tuple starts a new flow (including ACK/DATA/FIN/RST).
  No retired-tuple history or handshake admission gate is used.
- HyperTor defaults to idle=30 and active=120 seconds for **TCP, UDP and ICMP flows**;
  these are HyperTor experiment settings, not the standalone Rust defaults.
  DarkFlow compares elapsed whole seconds using integer truncation and strict
  `>` (idle=30 expires at 31 seconds, not at 30 seconds plus one microsecond).
  Zero is not disabled. Active expiry takes precedence over idle expiry.
  Configure both with `--pcap_idle_timeout` and `--pcap_active_timeout` (ABSl),
  `--idle-timeout` and `--active-timeout` (runner), or `IDLE_TIMEOUT` and
  `ACTIVE_TIMEOUT` (shell). Sweeps run on the current capture timestamp every
  5 seconds, including nontransport records; a matching tuple is also checked
  immediately before each update. End of capture exports remaining flows.
  Feature prefix truncation does not change membership, full packet count or
  observed flow duration.
- Native flow ABI 3 uses raw capture timestamps; no timestamp-era filtering
  is added to DarkFlow. Scapy excludes only extreme-time records before flow
  membership and timeout processing. The existing reference is the median UTC
  day of the first 4096 records (valid timestamps only), with a ±180-day window
  and a majority/EOF consistency check. A complete classic-PCAP record with an
  invalid microsecond/nanosecond fraction is skipped at its verified record
  boundary. Truncated/structurally invalid records still use the safe prefix
  policy. Ambiguous or unstable reference dates fail without publishing a cache.
  The backend-specific policy is part of raw-cache identity; the backends need
  not produce identical flows for timestamp-corrupt captures.
- Direction follows the first observed endpoint, except that a first SYN-ACK identifies the responder and reverses orientation. The raw 15-plane matrix
  keeps IP packet length, signed relative integer microseconds, flags, TTL
  and fragment indicators. `pkt_usec_seq[i]` is `floor(t_i_ns / 1000) -
  floor(t_first_ns / 1000)`, not IAT. DarkFlow's native CSV and flow binding
  export signed integer relative microseconds, even if capture order regresses.
  Nanosecond fractions below a microsecond are not retained by this feature.
  Raw SQLite and NetMamba+ FT caches preserve the source order/time. For derived
  sequences only, stable chronological sorting moves all packet fields and TCP
  headers together; the first retained arrival is the time origin. Equal-time
  packets preserve record order. IAT is the first difference of these actual
  timestamps after augmentation (float64, first IAT zero), before normalization
  or conversion to seconds. Zero padding is excluded. NetMamba+ encodes the same
  raw 20-packet prefix for clean evaluation and temporary support FT views;
  its original byte modality is unchanged, including capture-record order.
- Native DarkFlow extraction preserves native IDs, sequences and frame ordinal
  membership. NetMamba+ replays those ordinals using Scapy PcapReader directly;
  no DarkFlow FrameReader is needed. Scapy flow replay uses the
  same Python lifecycle as extraction. Both validate source and cache identity.

## Fallback, caches, and evaluation

A recognized native PCAP read/format error retries only that capture using
Scapy; unrelated runtime errors or a missing/incompatible native extension
are not silent fallbacks. Disable fallback with `--pcap_fallback_backend=none`
in HyperTor. A native tail-only truncation can preserve complete records.
Raw cache publishing is atomic. Per-capture effective backend and failure
reason are recorded in statistics and paired-view metadata.

Raw schema version 19, view version 22 and NetMamba+ paired schema 11 invalidate prior caches. Both backend
choices and their effective per-capture provenance enter cache identity.
Byte and paired feature cache identities include the raw version and flow mode.
Experiment directory names also include the new `flowdarkflow` tag. Re-extract and
retrain; do not compare new results against checkpoints using old flow pools.

File deduplication is enabled by default: PCAPs are skipped only when their
contents are byte-identical (SHA-256 verified), and identical files with
conflicting labels cause an error. Disable it with `--no-pcap-deduplicate`
(HyperTor runner), `--pcap_deduplicate=false` (HyperTor flags), or
`--no-deduplicate` (experiment adapters) when each capture must remain
independent. This is file-level deduplication, not packet/flow-level duplicate
removal. Flow-level train/validation/test splits remain flow-disjoint but are
not PCAP-grouped; highly related captures may still produce correlated samples.
For evaluation of cross-capture generalization, audit or separately group
splits by PCAP. Compare raw, eligible and retained counts, packet counts,
durations and per-capture fallback before attributing accuracy changes to
flow extraction. The native cause histogram separates idle, active, reset/FIN and EOF;
raw logs report total/accepted/rejected records. The legacy continuation-discard
counter stays zero for the new contract. Scapy reports
`timestamp_outlier_packet_count` (all flagged records),
`timestamp_excluded_transport_packet_count` (decoded TCP/UDP/ICMP records dropped
before membership), and `timestamp_invalid_packet_count` (records with missing
or invalid time that were never decoded/admitted). Legacy whole-flow quarantine
counters are zero for Scapy. Healthy records of a flow remain eligible.
Do not infer parser packet loss from a smaller flow count alone. A matching lifecycle does not imply identical decoder
coverage for malformed captures or uncommon linktypes.

## HyperTor/MAML/ProtoNet feature normalization

These three models share the same three-channel model view:

1. `direction * log1p(packet_length_bytes) / log1p(1500)`;
2. `direction * log1p(relative_elapsed_us) / log1p(120_000_000)`;
3. `direction * log1p(IAT_us) / log1p(1_000_000)`.

Timestamps are stably sorted and rebased to zero. IAT is computed from the
unsigned elapsed timestamps in float64, then multiplied by the current
packet's direction. The first packet has zero elapsed time and zero IAT;
padding remains zero. The denominators are fixed physical reference scales,
not clipping limits or statistics fitted on either split. `log1p` compresses
values above a reference without clipping them, so larger test values remain
distinguishable while avoiding an unbounded linear scale. This avoids
test-statistic leakage and keeps the train/test transform identical; it does
not artificially force a shifted Test distribution to match Train.

The shared raw SQLite schema is unchanged and continues to store the original
direction, packet length and relative timestamp for simulation and other
baseline-specific feature builders.

## Tests

```sh
PYTHONPATH=. pytest -q tests/test_cic_flow_partition.py tests/test_darkflow_native.py \
  tests/test_pcap_fallback_policy.py tests/test_pcap_cache.py \
  tests/test_baseline_flow_replay.py tests/test_adaptive_query_commands.py \
  tests/test_timestamp_quarantine.py tests/test_feature_extraction_integrity.py \
  tests/test_netmambaplus_ft_augmentation.py
```

Real-PCAP tests require Scapy, and native parity tests require an installed
DarkFlow extension. Tests using injected packet records/native flow batches
exercise the Python cache, generation identity, capture isolation and replay
without the native compiler or GPU.

### Diagnosing low flow counts

`completed_flows` counts finalized/exported flows, not active connections. A high-rate capture can legitimately show zero until a FIN/RST, timeout, or EOF. Each timeout exports one prefix-bearing flow instance; the next packet of that tuple can start another instance. It does not split on packet count. `RAW BUILD PROGRESS` now reports capture time span, pending packet count and native active/queued flow counts. `RAW FLOW INVENTORY` reports full accepted packets, per-protocol TCP/UDP/ICMP counts, stored prefix packets, capped flow count, and maximum packet count/duration. Inventory mismatches abort the unpublished SQLite build. Check these before interpreting class eligibility or changing timeouts.
