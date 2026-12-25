# DarkFlow native PCAP cache integration

## Architecture and compatibility

`data/darkflow/python` is a separate Cargo/PyO3 extension project, using the
DarkFlow submodule's shared streaming capture reader, `PacketFeatures` wire
parser and 15-column sequence field function. It does not run the DarkFlow CLI
or use CSV/Parquet intermediates. It does not build eBPF. The extension is
installed as `darkflow_native` via maturin.

For `cicflowmeter` and `legacy`, `hypertor/core/pcap_cache.py` continues to own flow partitioning. This is
intentional: DarkFlow CLI `BasicFlow` expiry/FIN/RST behaviour is different
from HyperTor's historical CICFlowMeter 0.4.2 offline partitioning. Replacing it
would change flow identities, episode pools and replay-based baselines.
Both `cicflowmeter` and `legacy` flow modes are retained. The default CLI
`darkflow` flow mode uses the Rust-native FlowTable (see below). The Python partitioner
sets direction and cumulative relative microseconds using the capture timestamp
high-water mark (including sub-microsecond gaps). All other sequence columns
come from the Rust DarkFlow implementation. The CLI's existing flow lifecycle
and timestamp conventions are not changed by the binding.

Rust reads a fixed-size capture buffer and returns bounded ordered batches
(default 4096 capture records, with an additional roughly 8 MiB bound for
replay frame batches); rejected records carry only a timestamp for
collection statistics. GIL release covers the file read and decode. No Scapy
packet objects are created during ordinary raw-cache extraction. Native byte
baseline replay requests original frames on the same backend and reconstructs
Scapy packets only for that path. Scapy is also used as a narrow per-file
fallback for recognized DarkFlow linktype/pcapng compatibility failures; it is
not the default parser. Raw rows never travel through text serialization.

## Cache contract

- Raw SQLite schema stays `flows(id, n, x, tcp_headers)`, `flow_stats`, `meta`,
  and `capture_stats`. `x` is a C-order, feature-major little-endian float64
  array of shape `(15, n)`, with `n <= packet_limit`. `tcp_headers` remains
  one byte per cached packet, zero if unknown or unsafe for TCP merging.
- Flow statistics include **all accepted packets**, not only the saved prefix.
  Capture statistics include all framed records, even filtered traffic.
- HyperTor views still select direction, IP length and time and normalize into
  float32 `(N, 1, 3, T)`. Other baselines retain all 15 raw fields.
- Raw cache version 8 and view cache version 11 invalidate caches created
  before native TCP generation splitting and format-error fallback.
  `parser_backend`/`flow_mode` remain part of the raw cache identity; the
  fallback policy remains part of the derived view identity.
  A Scapy fallback cache has its own `parser_backend=scapy` and effective
  `flow_mode` identity; it is never confused with a native DarkFlow cache.
- Existing atomic publication, source fingerprint/stat checks, file locks,
  labeling, deduplication, sampling and split logic are retained.
  `pcap_fallback_backend=scapy` retries only the capture with a recognized
  format error; `none` disables this retry. In native flow mode a missing or
  incompatible binding is a setup error (no dataset-wide Scapy downgrade).
  Other optional packet-decoder modes retain their binding fallback. I/O,
  configuration and unexpected errors propagate. Cache hits do not import the
  binding. The effective backend and mode are read from raw cache metadata on replay.
- Bump `RAW_CACHE_VERSION` on any subsequent semantic change to Rust decoding;
  bump `DARKFLOW_API_VERSION` and Rust `API_VERSION` together for ABI changes.
  No code/package hash is added to cache keys.

## Decoder scope

Supported native linktypes: Ethernet (1), Linux cooked v1/v2 (113/276), raw IP
(12/101), IPv4/IPv6 (228/229), and loopback/null (108/0). PCAPNG uses each
interface's linktype, time resolution, signed timestamp offset and snapshot
length. Timestamps are kept as signed nanoseconds (sub-nanosecond resolutions
are truncated). Recognized format errors (including unsupported linktypes,
obsolete pcapng Packet Blocks and corrupt records) are retried with Scapy when
fallback is enabled. A truncated final record is
different: the native reader has already recovered all preceding complete
records, so those flows are retained and `truncated_tail_offset` is recorded.
Corruption in the middle of a capture remains fatal for the native attempt;
its unpublished temporary DB is discarded before any Scapy retry.

The CIC mode accepts directly encapsulated IPv4 TCP/UDP, excludes VLAN traffic,
and permits decodable first fragments; legacy accepts IPv4/IPv6 TCP/UDP,
including VLAN, but excludes fragmented packets. Both honor `include_udp`.
The native decoder intentionally uses DarkFlow's wire field semantics, not
Scapy's recursive protocol dissections. Unusual encapsulations, malformed or
truncated IP/transport headers, IPv6 DF interpretation and capture formats may
therefore differ from the reference Scapy backend. Existing capture/time/flow
policies are preserved for ordinary supported captures; byte-for-byte parity
for all possible captures is not claimed. Compare on real datasets before
reusing scientific results. `--pcap_backend=scapy` is available for explicit
reference runs with separate cache keys.

## Build and verify

From the HyperTor root, with both repository patches applied:

```sh
./scripts/install_darkflow_binding.sh
poetry run python -c 'import darkflow_native as d; assert d.API_VERSION == 1; print(d.FEATURE_NAMES)'
DARKFLOW_REQUIRE_NATIVE=1 poetry run pytest -q tests/test_darkflow_native.py
poetry run pytest -q tests/test_pcap_cache.py tests/test_cic_flow_partition.py tests/test_baseline_flow_replay.py
```

The tests check ordered batch reading, pcap/pcapng, nanosecond timestamps,
15 columns, TCP options and IP flags, prefix truncation vs full statistics,
backend-separated cache keys, no decoder on cache hits, replay agreement and
atomic failure. `DARKFLOW_REQUIRE_NATIVE=1` makes a missing extension a test
failure instead of a skip. Tests requiring Scapy need the normal Poetry
runtime dependencies.

Use the existing `python -m hypertor.build_pcap_cache` or your training script
with existing arguments; optionally add `--pcap_backend=darkflow` explicitly.
On the first run expect `[RAW MISS]` and `[RAW BUILD START] ... backend=darkflow`;
on the second identical run expect a view or raw cache hit. Changing only
augmentation should not trigger a new native decode. Check dataset flow counts,
class counts and raw samples against a reference run before comparing models.

To verify the Rust CLI is unaffected, run from `data/darkflow`:

```sh
cargo fmt --all
cargo fmt --manifest-path python/Cargo.toml
cargo check --locked -p darkflow
cargo test --locked -p darkflow
cargo check --manifest-path python/Cargo.toml
```

The binding has its own Cargo.lock (generated at first build; commit it to the
submodule for reproducible installs). The main DarkFlow Cargo.lock and HyperTor
Poetry lock are intentionally unchanged. Build the binding locally from the
submodule checkout, not a standalone source distribution containing only the
`python` directory.

## Native DarkFlow flow-level mode

The native mode is opt-in, so existing CICFlowMeter experiments and their
cache keys remain unchanged:

```sh
--pcap_backend=darkflow --pcap_flow_mode=darkflow --pcap_idle_timeout=240
```

`darkflow + cicflowmeter` and `darkflow + legacy` still use the existing
packet-level binding and Python flow policies. `scapy + darkflow` is invalid.

`FlowReader` directly reuses the Rust CLI's `FlowTable` and `Darkflow` sequence
implementation, with an in-memory typed export adapter. It returns feature-
major float64 BLOBs for complete finalized flows. `pcap_cache.py` writes these
bytes to the existing `flows.x` column without recomputing any of the 15
features. `pcap_packet_limit` caps the retained prefix, not the actual flow
lifetime or its full packet count. The existing `flow_stats`, `capture_stats`,
`meta`, SQLite atomic publish, NPZ view, split, and sampling logic are retained.
The flow API has its own version; previous bindings must be rebuilt to use it.

Native mode adds `native_flow_meta(id, first_us, last_us, expire_cause,
ordinals)` only to native raw databases. IDs are first capture-record ordinals,
so expiration export order does not affect IDs. Ordinals are stored through
`max(packet_limit, 5)` packets (or actual flow length), enabling NetMamba-style
raw-frame replay of the exact same native membership without Python splitting.
The replay validates source stat, optional SHA256, prefix lengths, ordinal
order/uniqueness, and relative timestamps. It does not recompute the whole
flow or its statistics; it trusts the native metadata in the published DB.
Only raw-byte baselines need Scapy to reconstruct selected frames.

Cache identity in native mode includes the native flow API version,
`active_timeout=3600`, `expiration_check_interval=60`, and the existing idle
option. Active/check settings are fixed to CLI defaults in Hypertor, but can
be configured in the standalone `FlowReader` API. Native idle timeout must be
a whole nonnegative number of seconds; zero is not disabled, as the native
CLI uses a strict whole-second `>` comparison. Hypertor keeps its usual idle
default of 240; use 120 if matching the default DarkFlow CLI. Native Flow API
v2, raw cache version 8 and view cache version 11 prevent reuse of v1 flow
membership. Cache hits do not load the Rust extension.

Native semantics differ from CICFlowMeter: five-tuple keys including protocol,
TCP RST/FIN completion, active/idle expiration, TCP generation splitting on
new bare SYN (different ISN/direction), inferred initiator from an initial
SYN-ACK, IPv4/IPv6, and microsecond relative timestamps based on first arrival.
A same-direction SYN with the same ISN is treated as a retransmission, and an
initial SYN-ACK can identify a reordered initiating SYN. Each PCAP has its
own FlowTable and each finalized flow gets a capture-local first record ordinal;
its global identity is the raw DB path plus that ordinal, never the five-tuple. TCP/UDP only (the CLI also supports ICMP). Strict linktype-aware
capture decoding can differ from the CLI on unusual/truncated encapsulations.
Native raw elapsed timestamps may regress or be negative. SQLite retains the
exact values; the model and TCP augmentation receive the existing nonnegative
high-water time representation. Model input stays `(N, 1, 3, T)`.

### Rebuild and test

```sh
cd data/darkflow
cargo check --manifest-path python/Cargo.toml --locked
cargo fmt --manifest-path python/Cargo.toml
cd ../..
./scripts/install_darkflow_binding.sh
DARKFLOW_REQUIRE_NATIVE=1 poetry run pytest -q tests/test_darkflow_native.py
# Optional actual CLI sequence parity check (TCP/UDP capture):
DARKFLOW_REQUIRE_NATIVE=1 DARKFLOW_CLI="$PWD/data/darkflow/target/release/darkflow" \
  poetry run pytest -q tests/test_darkflow_native.py -k matches_cli
```

For direct binding use and the complete binary contract, see
`data/darkflow/python/README.md`.


## NetMamba and NetMambaPlus environments

The DarkFlow binding uses `abi3-py311` and requires CPython 3.11 or newer.
Install it separately into each environment that runs native feature extraction.
From the HyperTor repository root, for example:

```sh
PYTHON="$(pyenv root)/versions/netmambaplus/bin/python" ./scripts/install_darkflow_binding.sh
./scripts/install_darkflow_binding.sh  # HyperTor Poetry environment
```

NetMamba (Python 3.10) is a deliberate exception to the default native mode
in `scripts/run_experiments.py`. It uses the existing Scapy decoder and Python
CICFlowMeter partitioner even when a global `darkflow` mode is requested;
explicit `legacy` remains supported. Its byte encoder, five-packet prefix and
1600-byte model input are unchanged. No Rust extension is needed, including on
a cold cache or during packet replay. The shared SQLite bookkeeping is retained
but uses a separate `parser_backend=scapy` identity. NetMamba's model never
consumes the sequence rows in that cache.

NetMambaPlus (Python 3.11) retains its original Scapy packet objects, byte
encoder, debiasing and 1600-byte representation. In native flow mode the
Rust flow ordinals select the exact same packets for the byte encoder and the
sequence row: the existing `FrameReader` is used for this indexed replay, not
to compute the byte encoding. Direction, IP length and elapsed microseconds
come from the DarkFlow SQLite matrix, not from Scapy frame length or replay
packet timestamps. Only the model view normalizes non-monotonic elapsed time
and converts it to IAT seconds. The historical non-native modes keep their
previous frame-length/time representation.

`run_experiments.py` records the effective per-model PCAP policies in its
experiment matrix. NetMamba result directories contain `backendscapy`, and
native NetMambaPlus directories contain `seqdarkflow_v2` so earlier runs are
not mistaken for these corrected runs. No global raw-cache schema bump is
needed; native flow contents are unchanged and the NetMambaPlus view cache
identity includes the sequence source. Regenerate the commands and paired
views. NetMamba's Scapy/CICFlowMeter flow pool can differ from the native
DarkFlow flow pool used by other models, so identical split seeds do not imply
identical flow IDs or an exactly matched cross-model test set.

### Damaged capture policy

Hypertor keeps DarkFlow as the primary parser. All recognized `PcapReadError`
format failures (including corrupt oversized records) are retried per file
with Scapy. When the requested
flow mode is native `darkflow`, this fallback uses the legacy bidirectional
Scapy partitioner, which supports IPv4 and IPv6; when the requested mode is
`cicflowmeter` or `legacy`, that mode is preserved. Consequently, a dataset may
contain mixed effective modes if only some files require fallback. The exact
backend, flow mode, fallback reason, flow count and packet count are recorded
per PCAP in `per_pcap_extraction` and `fallback_pcaps`; do not assume all files
used native flow partitioning when this list is nonempty.

A truncated final record is recovered differently: all complete preceding
records and their finalized flows are retained, while the offset and retained
packet count are recorded in `truncated_tail_pcaps`. No record boundary is
guessed and the source PCAP is never rewritten. A corrupt middle record
invalidates the native attempt; Scapy then reads the original file from the
start. A successful fallback is marked as Scapy/legacy, not native. The
fallback does not guarantee recovery of corrupted records. I/O, native
binding/ABI, configuration, flow-inventory and SQLite errors are not converted
into a fallback or silently accepted. The byte-only NetMamba path continues to
use its existing Scapy/CICFlowMeter path.

The shared collector logs `[PCAP ERROR SKIP]` and writes an atomic JSON report
under `<cache-dir>/pcap/<dataset>/pcap_errors/`. The report contains successful
fallbacks and skipped paths, source fingerprints, primary/fallback errors and
the selected fallback policy. Failed sources are retried during subsequent raw
collections. Views include fallback/truncation metadata and log it on cache
hits without loading the parser. If all captures fail, the report is still
written and training fails clearly. Normal input inventory changes invalidate
views; raw version 8 / view version 11 invalidate the old data and view keys.
Use a new experiment result root to avoid reusing model checkpoints from the
old flow population.

### Diagnostics

`[PCAP VIEW HASH]` is emitted for HyperTor and the six comparison adapters,
with their actual model-specific cache identities, on both cache hits and
misses. `[PCAP FILE FLOW DISTRIBUTION]` reports original/eligible counts for
one PCAP; `[PCAP NATIVE FLOW CAUSES]` gives original/eligible counts by native
expiration reason, including `TCP New SYN`; `[PCAP FLOW DISTRIBUTION]` reports
class-wide original/eligible/retained totals. Compare these logs against an
explicit Scapy reference run (same inventory, labels, deduplication, idle
240 s and minimum 5 packets). Native flows also differ from the historical
CICFlowMeter 90/120 s duration GC and FIN behavior, so equal idle timeouts do
not imply equal counts. Do not force native counts to match the old table.
