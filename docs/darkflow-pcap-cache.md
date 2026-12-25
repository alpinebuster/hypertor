# PCAP backends and flow identity

Only two backend choices are supported: `darkflow` (default) and `scapy`.
The single flow contract is recorded as `cicflowmeter` in metadata; it is
not a selectable mode or a promise of exact parity with upstream CICFlowMeter.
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
  IP version, transport protocol and both IP/port endpoints. IPv4/IPv6 and
  TCP/UDP are supported; UDP can be disabled. TCP and UDP cannot merge.
- Identity is the first capture record ordinal, local to its source-specific
  raw SQLite file. The same five-tuple can produce several independent flows.
  A new initiating SYN starts a new generation; retransmitted SYN with the
  same initiator and initial sequence does not. SYN-ACK-first capture uses the
  inferred initiating sequence. A SYN-ACK with a different initiating or
  responder ISN can also start a new generation if the new SYN was missed.
  RST or both FINs acknowledged closes the flow.
- Idle timeout defaults to 5 whole seconds, active timeout to 120 seconds;
  the native strict microsecond expiry rule and 5-second capture-clock sweep are used.
  These numeric defaults match CICFlowMeter's 120s flow timeout and 5s
  activity timeout; upstream uses the latter for active/idle statistics,
  not as a strict eviction rule. Here it is a hard idle expiry.
  An expired flow is exported once. TCP history remains until capture EOF:
  packets of the same tuple cannot open another sample unless a distinct
  initiating SYN or SYN-ACK supplies new handshake evidence. A first-seen
  tuple can start midstream. FIN/RST and idle export use the same guard.
  UDP has no handshake: it can reopen after a genuine gap greater than the
  idle timeout, measured including discarded packets. Configure both with `--pcap_idle_timeout` and
  `--pcap_active_timeout` (ABSl), `--idle-timeout` and `--active-timeout`
  (runner), or `IDLE_TIMEOUT` and `ACTIVE_TIMEOUT` (shell).
  End of capture closes remaining flows. Capture-clock sweeps use the greatest
  observed timestamp (including nontransport records); raw feature timestamps
  are unchanged. Feature prefix truncation does not
  change membership, full packet count or observed flow duration.
- Direction follows the first observed endpoint, except that a first SYN-ACK identifies the responder and reverses orientation. The raw 15-plane matrix
  keeps IP packet length, signed relative integer microseconds, flags, TTL
  and fragment indicators. Model views handle non-monotonic time consistently.
  NetMamba+ must not overwrite the cached IP length or time with frame values.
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

Raw schema version 13 and view version 16 invalidate prior caches. Both backend
choices and their effective per-capture provenance enter cache identity.
Byte and paired feature caches have their own bumped schemas. Re-extract and
retrain; do not compare new results against checkpoints using old flow pools.

File deduplication is disabled by default to preserve independent PCAPs,
including byte-identical files. Opt in only if that is desired. Flow-level
train/validation/test splits remain flow-disjoint but are not PCAP-grouped;
identical or highly related captures may still produce correlated samples.
For evaluation of cross-capture generalization, audit or separately group
splits by PCAP. Compare raw, eligible and retained counts, packet counts,
durations and per-capture fallback before attributing accuracy changes to
flow extraction. The native cause histogram separates TCP restart, idle,
active, reset/FIN and EOF; raw logs report total/accepted/rejected records plus deliberately discarded continuations. Accepted means assigned to an exported flow, not all decodable transport packets.
Do not infer parser packet loss from a smaller flow count alone. A matching lifecycle does not imply identical decoder
coverage for malformed captures or uncommon linktypes.

## Tests

```sh
PYTHONPATH=. pytest -q tests/test_cic_flow_partition.py tests/test_darkflow_native.py \
  tests/test_pcap_fallback_policy.py tests/test_pcap_cache.py \
  tests/test_baseline_flow_replay.py tests/test_adaptive_query_commands.py
```

Real-PCAP tests require Scapy, and native parity tests require an installed
DarkFlow extension. Tests using injected packet records/native flow batches
exercise the Python cache, generation identity, capture isolation and replay
without the native compiler or GPU.

### Diagnosing low flow counts

`completed_flows` counts finalized/exported flows, not active connections. A high-rate capture can legitimately show zero until a FIN/RST, timeout, new TCP generation, or EOF. The timeout exports one prefix-bearing sample for the connection, not repeated samples of its middle or tail. It does not split on packet count. `RAW BUILD PROGRESS` now reports capture time span, pending packet count and native active/queued flow counts. `RAW FLOW INVENTORY` reports full accepted packets, stored prefix packets, capped flow count, and maximum packet count/duration. Inventory mismatches abort the unpublished SQLite build. Check these before interpreting class eligibility or changing timeouts.
