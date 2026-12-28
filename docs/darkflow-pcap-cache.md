# DarkFlow native PCAP extraction and raw-byte replay

HyperTor uses **one flow extractor: DarkFlow's native Rust binding**. There is
no Scapy flow parser, alternate partitioner, or fallback. `--pcap-backend`
accepts only `darkflow`; the shell launchers use the fixed `PCAP_BACKEND=darkflow`
setting.

The original `darkflow` binary and the Python binding share the same
RustiFlow-derived packet decoder, `FlowTable`, `BasicFlow`, TCP lifecycle,
timeout sweeps, direction handling, and `Darkflow` sequence feature update.
The Python binding does not select a CICFlowMeter/legacy mode.

## Usage and installation

Install the native binding in the environment that performs PCAP preparation:

```sh
./scripts/install_darkflow_binding.sh
PYTHON=/absolute/path/to/python ./scripts/install_darkflow_binding.sh
```

The binding requires CPython 3.11+. NetMamba's adapter process uses both
DarkFlow extraction and the upstream model code, so that environment also
needs the binding. NetMamba+ preparation needs it in the HyperTor preparation
environment; its model-only environment does not.

Protocol policy is TCP-only by default (appropriate for Tor). `include_udp=True`,
`--include-udp`, or `INCLUDE_UDP=1` opts into UDP and ICMPv4/v6. This is a
dataset admission policy; it does not change flow keying or lifecycle.

## Shared RustiFlow flow lifecycle

- One capture owns one independent flow table. A bidirectional key includes IP
  version, protocol and both IP/port endpoints. Different protocols cannot
  merge. ICMP has zero transport ports and remains isolated by IP version,
  protocol and endpoint pair.
- Identity is the first capture-record ordinal, local to its source-specific
  raw SQLite file. The same endpoint tuple can produce several independent
  flow generations after timeout/export. A SYN or SYN-ACK does not split a live
  tuple. RST or acknowledged FIN teardown closes the flow. After export, the
  next packet for that tuple starts a new flow.
- Direction follows the first observed endpoint, except that a first SYN-ACK
  identifies the responder and reverses orientation. The binding returns the
  oriented `BasicFlow` endpoints so HyperTor's tuple inventory uses the same
  identity as the Rust flow table.
- HyperTor's shared adapter defaults are idle=30 and active=120 seconds. The
  FlowReader uses the same integer-microsecond capture clock and 60-second
  expiration sweep as the offline CLI. Elapsed whole seconds are compared
  with strict `>`; idle=30 expires at 31 seconds, not at 30 seconds plus one
  microsecond. Zero is not
  disabled. Active expiry takes precedence over idle expiry. Sweeps run on the
  current capture timestamp, including nontransport records, and a matching
  tuple is checked immediately before each update. End of capture exports
  remaining flows.
- Feature prefix truncation does not change flow membership, full packet
  count, observed duration or TCP teardown. The sequence is updated before
  `BasicFlow` advances its packet timestamp/TCP lifecycle state, matching the
  RustiFlow feature-update order.

## Packet decoding and sequence timestamps

The CLI and Python FlowReader use the same decoder from the DarkFlow source
tree, ported from RustiFlow's offline PCAP path: Ethernet, Linux cooked (SLL),
one VLAN tag, IPv4 and IPv6. Unsupported link types or malformed network
headers are not sent through a second Python/Scapy flow parser.

The raw 15-plane sequence retains packet length, relative capture-order
microseconds, direction, TCP flags, TTL and fragment indicators.
`pkt_usec_seq[i]` is `max(0, t_i_us - t_first_us)` (Rust
`saturating_sub`), not IAT. Capture-order regressions therefore produce zero
rather than a negative relative timestamp. The sequence feature is microsecond-based;
sub-microsecond fractions are not retained. The raw-frame byte adapter still
receives the original nanosecond timestamp. The Python FlowReader and binary
share this decoder and flow logic.

## NetMamba and NetMamba+ byte modality

The byte modality remains unchanged. Within the shared HyperTor PCAP/cache
pipeline, Scapy is restricted to this path:

1. DarkFlow selects a flow and records the original capture ordinals.
2. `FrameReader` retrieves the exact original frames at those ordinals, along
   with timestamp, linktype and wire length.
3. Scapy decodes only those selected frame bytes for the NetMamba or
   NetMamba+ byte encoder.

Scapy does not read/partition captures for sequence extraction, assign flow
membership, or produce sequence features. The NetMamba and NetMamba+ sequence
arrays always come from the native DarkFlow flow inventory.

## Caches, evaluation and integrity

Raw cache publishing is atomic. Per-capture metadata records the fixed
`darkflow` parser/flow contract; no fallback backend or fallback reason exists.
A missing or incompatible extension is a setup error. A malformed or
truncated capture (including an `incomplete record at offset ...` parser error)
is skipped as a whole source PCAP; its error type, message and byte offset are
written to the `pcap_errors` report. Other valid PCAPs continue to load. The
reader does not silently keep a prefix from a damaged capture.

This patch bumps the raw cache to version 21, keeps the model-view cache at
version 22, bumps the NetMamba byte cache to schema 6 and the NetMamba+ paired
cache to schema 14. The Python extension exports `API_VERSION=3` and
`FLOW_API_VERSION=5`. Rebuild raw caches, byte caches and checkpoints; do not
reuse checkpoints generated from the previous flow/decoder ABI.

File deduplication is enabled by default: PCAPs are skipped only when their
contents are byte-identical (SHA-256 verified), and identical files with
conflicting labels cause an error. Disable it with `--no-pcap-deduplicate`
(HyperTor runner), `--pcap_deduplicate=false` (HyperTor flags), or
`--no-deduplicate` (experiment adapters) when each capture must remain
independent. This is file-level deduplication, not packet/flow-level duplicate
removal. Flow-level train/validation/test splits remain flow-disjoint but are
not PCAP-grouped; highly related captures may still produce correlated samples.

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

The shared raw SQLite schema continues to store original direction, packet
length and relative timestamp for simulation and baseline-specific feature
builders.

## Tests

```sh
PYTHONPATH=. pytest -q tests/test_darkflow_native.py tests/test_pcap_cache.py \
  tests/test_baseline_flow_replay.py tests/test_adaptive_query_commands.py \
  tests/test_timestamp_policy_parity.py tests/test_feature_extraction_integrity.py \
  tests/test_netmambaplus_ft_augmentation.py
```

Real-PCAP byte replay tests require Scapy. Native parity tests require the
DarkFlow extension. Python-only tests can inject FlowReader/FrameReader batches
to exercise cache identity, capture isolation and replay without the Rust
compiler or GPU.

### Diagnosing low flow counts

`completed_flows` counts finalized/exported flows, not active connections. A
high-rate capture can legitimately show zero until a FIN/RST, timeout or EOF.
Each timeout exports one prefix-bearing flow instance; the next packet of that
tuple can start another instance. It does not split on packet count. `RAW BUILD
PROGRESS` reports capture time span, pending packet count and native active/
queued flow counts. `RAW FLOW INVENTORY` reports full accepted packets,
per-protocol counts (TCP-only by default), stored prefix packets, capped flow
count and maximum packet count/duration. Inventory mismatches abort the
unpublished SQLite build.
