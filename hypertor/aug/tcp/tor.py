import dataclasses
import math
import random
from typing import Optional

import numpy as np

from hypertor.sequence_config import resolve_sequence_length
from absl import flags

from hypertor.sequence_time import chronological_sequence

# PyTorch is an optional project extra. TCP augmentation itself only needs
# NumPy; keep deterministic Torch seeding when the extra is installed.
try:
    import torch
except ImportError:  # pragma: no cover - exercised in minimal installations
    torch = None

FLAGS = flags.FLAGS


def _normalize_seed_range(values) -> tuple[int, int]:
    """Normalize an Abseil list/string to an inclusive (first, last) range."""
    if isinstance(values, (str, int, np.integer)):
        raw_values = str(values).split(",")
    else:
        raw_values = list(values)

    seeds = [int(value) for value in raw_values if str(value).strip()]
    if len(seeds) == 1:
        seeds.append(seeds[0])
    if len(seeds) < 2:
        raise ValueError("simulation_seeds must contain at least one integer")
    first, last = seeds[:2]
    if first < 0 or last < first:
        raise ValueError("simulation_seeds must be nonnegative and ordered")
    return first, last


@dataclasses.dataclass
class TCPAugmentationConfig:
    """TCP augmentation configuration."""

    simulate_nagle: bool = False
    simulate_packet_shift: bool = False
    simulate_packet_loss: bool = False
    simulate_packet_duplication: bool = False

    # Per-flow upper bound for packet loss/shift/duplication probability.
    # Conservative default: the simulator draws a per-flow rate uniformly in
    # [0, max_rate], so 0.365 means an expected 18.25% loss/reorder rate.
    # Keep the default perturbation small; stronger stress tests should opt in.
    max_rate: float = 0.05
    max_rtt: float = 0.011  # seconds
    mss: int = 1460
    seed: Optional[int] = None
    anomaly_delay: float = 0.3  # seconds
    anomaly_probability: float = 0.01
    loc: float = 6e-06  # 6 μs
    scale: float = 0.012  # 12 ms
    target_seq_len: int = 32
    drop_seq_len: int = 5
    num_newold_flows: int = 1
    # Inclusive pool of deterministic simulator seeds. The cache builder picks
    # one seed per selected source Flow; a range never multiplies sample count.
    simulation_seeds: tuple[int, int] = (2026, 2026)
    # Zero means augment every eligible TCP source Flow in the training pool.
    # Each source receives one deterministic view; it is not duplicated as an
    # independent Flow, so Support/Query sampling remains source-disjoint.
    simulation_samples_perclass: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_rate) or not 0 <= self.max_rate < 1:
            raise ValueError("max_rate must be finite and in [0, 1)")
        if not math.isfinite(self.max_rtt) or self.max_rtt < 0:
            raise ValueError("max_rtt must be finite and nonnegative")
        integer_parameters = {
            "mss": self.mss,
            "target_seq_len": self.target_seq_len,
            "drop_seq_len": self.drop_seq_len,
            "num_newold_flows": self.num_newold_flows,
        }
        for name, value in integer_parameters.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")
        if (
            not math.isfinite(self.loc)
            or self.loc < 0
            or not math.isfinite(self.anomaly_delay)
            or self.anomaly_delay < 0
            or not math.isfinite(self.anomaly_probability)
            or not 0 <= self.anomaly_probability <= 1
        ):
            raise ValueError(
                "loc/anomaly_delay must be finite and nonnegative and "
                "anomaly_probability must be in [0, 1]"
            )

        self.simulation_seeds = _normalize_seed_range(self.simulation_seeds)


def make_tcp_augmentation_config():
    return TCPAugmentationConfig(
        simulate_nagle=FLAGS.simulate_nagle,
        simulate_packet_shift=FLAGS.simulate_packet_shift,
        simulate_packet_loss=FLAGS.simulate_packet_loss,
        simulate_packet_duplication=FLAGS.simulate_packet_duplication,
        target_seq_len=resolve_sequence_length(
            FLAGS.seqlen, FLAGS.flows_shape, FLAGS.tcpsim_target_seq_len
        ),
        drop_seq_len=FLAGS.drop_seq_len,
        num_newold_flows=FLAGS.newold_flows,
        simulation_seeds=_normalize_seed_range(FLAGS.simulation_seeds),
        simulation_samples_perclass=FLAGS.simulation_samples_perclass,
    )


class TCPSequenceSimulator:
    """
    1. Nagle, aggregating small packets

    2. Packet Duplication (TCP Retransmission/Fragmentation)
       2.1 RTO (Retransmission Timeout)
        → t_retx = t_original + RTO, originally
        →1 large packet → divided into 2-3 small packets
       2.2 Fast Retransmission
        → t_retx = t_original + 3×mean_iat

    3. Packet Sequence Shift (Out-of-Order Arrival)
    4. Packet Loss
    """

    def __init__(
        self,
        aug_config: TCPAugmentationConfig,
        data: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
    ):
        self.aug_config = aug_config

        if self.aug_config.seed is not None:
            seed = self.aug_config.seed

            # Python random
            random.seed(seed)
            # NumPy random
            np.random.seed(seed)
            # Torch is optional for preprocessing-only installations.
            if torch is not None:
                torch.manual_seed(seed)

                # Torch CUDA
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

        # TCP: Round Trip Time
        self.max_rtt = self.aug_config.max_rtt
        # TCP: Maximum Segment Size
        # MSS = ETHER_MTU - IP_HEADER - TCP_HEADER
        #     = 1500 - 20 - 20
        #     = 1460 bytes
        self.mss = self.aug_config.mss

        self.max_rate = self.aug_config.max_rate
        self.anomaly_delay = self.aug_config.anomaly_delay
        self.loc = self.aug_config.loc
        self.scale = self.aug_config.scale
        self.target_seq_len = self.aug_config.target_seq_len

        if labels is not None:
            self.len = len(labels)
        self.labels = labels  # [num_samples,]
        self.data = data  # [num_samples, num_features, seq_len] or [all_classes, all_samples, F, C, T]

        self.delays: Optional[list[float]] = None
        self.relative_send_times: Optional[list[float]] = None

    @staticmethod
    def _validate_sequence(seq: np.ndarray, method: str) -> np.ndarray:
        """Validate the [features, packets] layout used by TCP augmentation."""
        array = np.asarray(seq)
        if array.ndim != 2:
            raise ValueError(f"{method} expects a 2D [features, packets] array")
        if array.shape[0] < 3:
            raise ValueError(
                f"{method} requires at least 3 feature rows (direction, length, time)"
            )
        if array.shape[1] == 0:
            raise ValueError(f"{method} received an empty packet sequence")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{method} requires finite numeric features")
        return array

    def random_delay_distribution(
        self, seq_length: int
    ) -> tuple[list[float], list[float]]:
        if seq_length < 0:
            raise ValueError("seq_length must be nonnegative")

        delays: list[float] = []
        while len(delays) < seq_length:
            t = random.random()
            if t < self.aug_config.anomaly_probability:
                delays.append(self.anomaly_delay)
            else:
                delays.append(np.random.exponential(scale=self.scale) + self.loc)

        relative_send_times = np.cumsum(delays).tolist()
        return delays, relative_send_times

    def simulate_nagle(
        self, in_seq: np.ndarray, mss: int, *, tcp_header_bytes=None
    ) -> np.ndarray:
        """Conservatively coalesce adjacent TCP data in an observed RTT window.

        Length is IP total length, not TCP payload. Header sizes must come
        from the decoder; a CSV/three-row sequence cannot establish them.
        Unknown headers, pure ACKs, control flags, fragments and full-sized
        packets are never split or merged. This is a feature-level heuristic,
        not a reconstruction of TCP sequence/acknowledgment numbers.
        """
        in_seq = self._validate_sequence(in_seq, "simulate_nagle")
        if mss <= 0:
            raise ValueError("mss must be positive")
        if tcp_header_bytes is None or in_seq.shape[1] <= 2 or self.max_rtt == 0:
            return in_seq.copy()
        headers = np.asarray(tcp_header_bytes)
        if headers.shape != (in_seq.shape[1],):
            raise ValueError("TCP header metadata must align with packets")
        if in_seq.shape[0] < 15:
            # Without flags and fragmentation fields we cannot safely merge.
            return in_seq.copy()

        def eligible(i):
            header = headers[i]
            payload = in_seq[1, i] - header
            # FIN, SYN, RST, PSH, URG, CWR, ECE, MF are barriers. Require ACK.
            return (
                in_seq[0, i] in (-1, 1)
                and 40 <= header <= 120 and header % 4 == 0
                and 0 < payload < mss
                and in_seq[8, i] == 1
                and not np.any(in_seq[[4, 5, 6, 7, 9, 10, 11, 14], i])
            )

        # Retain startup packets. Use actual elapsed microseconds rather than
        # independently sampled inter-packet delays to decide coalescing.
        result = [in_seq[:, 0].copy(), in_seq[:, 1].copy()]
        i = 2
        while i < in_seq.shape[1]:
            merged = in_seq[:, i].copy()
            if not eligible(i):
                result.append(merged)
                i += 1
                continue
            header = headers[i]
            payload = merged[1] - header
            start_time = merged[2]
            window_us = random.random() * self.max_rtt * 1_000_000
            j = i + 1
            while j < in_seq.shape[1] and eligible(j):
                pkt = in_seq[:, j]
                if (
                    pkt[0] != merged[0] or headers[j] != header
                    or pkt[2] < merged[2] or pkt[2] - start_time > window_us
                    or payload + pkt[1] - header > mss
                    or payload + pkt[1] > 1500
                ):
                    break
                payload += pkt[1] - header
                merged = pkt.copy()
                merged[1] = header + payload
                j += 1
            result.append(merged)
            i = j
        return np.asarray(result, dtype=in_seq.dtype).T

    def simulate_packet_loss(self, in_seq: np.ndarray) -> np.ndarray:
        """Drop packets at a random per-flow rate, retaining the first packet."""
        in_seq = self._validate_sequence(in_seq, "simulate_packet_loss")
        if in_seq.shape[1] <= 1 or self.max_rate == 0:
            return in_seq.copy()

        seq_t = in_seq.T.tolist()
        res: list[list] = [seq_t[0]]
        loss_rate = random.random() * self.max_rate
        for pkt in seq_t[1:]:
            if random.random() >= loss_rate:
                res.append(pkt)
        return np.asarray(res, dtype=in_seq.dtype).T

    def simulate_packet_duplication(self, in_seq: np.ndarray) -> np.ndarray:
        """Duplicate packets using a bounded per-flow probability.

        The first packet is retained without duplication. The probability of
        an additional copy is halved after each successful duplicate, up to
        three copies per original packet.
        """
        in_seq = self._validate_sequence(in_seq, "simulate_packet_duplication")
        if in_seq.shape[1] <= 1 or self.max_rate == 0:
            return in_seq.copy()

        seq_t = in_seq.T.tolist()
        res: list[list] = [seq_t[0]]
        max_dup = 3
        duplication_rate = random.random() * self.max_rate
        time_offset_usec = 0

        for pkt in seq_t[1:]:
            pkt_time_us = float(pkt[2])
            base_pkt = pkt.copy()
            base_pkt[2] = pkt_time_us + time_offset_usec
            res.append(base_pkt)

            dup_count = 0
            cur_rate = duplication_rate
            # Use '<' so max_rate=0 disables duplication and a smaller rate
            # really means fewer retransmission-like copies.
            while dup_count < max_dup and random.random() < cur_rate:
                dup_delay, _ = self.random_delay_distribution(seq_length=1)
                time_offset_usec += int(dup_delay[0] * 1_000_000)

                dup_pkt = pkt.copy()
                dup_pkt[2] = pkt_time_us + time_offset_usec
                res.append(dup_pkt)

                dup_count += 1
                cur_rate *= 0.5

        return np.asarray(res, dtype=in_seq.dtype).T

    def simulate_packet_shift(self, in_seq: np.ndarray) -> np.ndarray:
        """Reorder packet features while keeping arrival-time slots ordered.

        The first packet is fixed. A random subset of the remaining positions
        is swapped to model out-of-order arrival without changing the ordered
        timestamp feature used by downstream models.
        """
        in_seq = self._validate_sequence(in_seq, "simulate_packet_shift")
        seq_len = in_seq.shape[1]
        if seq_len <= 2 or self.max_rate == 0:
            return in_seq.copy()

        new_order = list(range(seq_len))
        shift_rate = random.random() * self.max_rate
        for index in range(1, seq_len):
            if random.random() < shift_rate:
                swap_index = random.randrange(1, seq_len)
                new_order[index], new_order[swap_index] = (
                    new_order[swap_index],
                    new_order[index],
                )

        out = in_seq[:, new_order].copy()
        # Timestamp values represent ordered arrival slots, not the original
        # packet identity; keep them monotonic while other packet fields move.
        time_idx = 2
        out[time_idx] = in_seq[time_idx]
        return out

    def augment_tcp_sequence(self, seq: np.ndarray, *, tcp_header_bytes=None) -> np.ndarray:
        # seq -> [num_features, seq_len] or [C, T]
        if seq is None:
            raise ValueError("Input sequence is empty or None")
        # Cumulative microseconds must remain float64 until downstream IAT
        # differencing. Remove padding before any packet-level operations.
        _data = self._validate_sequence(seq, "augment_tcp_sequence").astype(np.float64)
        _data, tcp_header_bytes = chronological_sequence(_data, tcp_header_bytes)
        present = _data[0] != 0
        if tcp_header_bytes is not None:
            tcp_header_bytes = tcp_header_bytes[present]
        _data = _data[:, present]
        if not _data.shape[1]:
            raise ValueError("Input sequence has no valid packets")
        minimum = min(self.aug_config.drop_seq_len, _data.shape[1], self.target_seq_len)

        # The priority order is:
        #    → RTO timeout retransmission
        #    → Fast Retransmit
        #    → normal sending (subject to Nagle restrictions)
        if self.aug_config.simulate_nagle:
            candidate = self.simulate_nagle(
                _data, self.mss, tcp_header_bytes=tcp_header_bytes
            )
            if candidate.shape[1] >= minimum:
                _data = candidate

        # Build a list of tuples: (method_function, enabled_flag)
        ops = [
            (self.simulate_packet_shift, self.aug_config.simulate_packet_shift),
            (self.simulate_packet_loss, self.aug_config.simulate_packet_loss),
            (
                self.simulate_packet_duplication,
                self.aug_config.simulate_packet_duplication,
            ),
        ]
        # Keep only enabled operations
        enabled_ops = [func for func, enabled in ops if enabled]
        # Shuffle order
        random.shuffle(enabled_ops)
        # Apply in random order
        for func in enabled_ops:
            candidate = func(_data)
            if candidate.shape[1] >= minimum:
                _data = candidate

        return self._fit_seq(_data)

    def _fit_seq(self, seq_x: np.ndarray) -> np.ndarray:
        # [num_features, seq_len]
        seq_x = np.asarray(seq_x)
        if seq_x.ndim != 2:
            raise ValueError("_fit_seq expects a 2D [features, packets] array")
        if self.target_seq_len <= 0:
            raise ValueError("target_seq_len must be positive")
        _, current_seq_len = seq_x.shape

        if current_seq_len > self.target_seq_len:
            # If it's too long, cut it out first
            seq_x = seq_x[:, : self.target_seq_len]
        else:
            # Pad to the specified length
            pad_width = ((0, 0), (0, self.target_seq_len - current_seq_len))
            seq_x = np.pad(
                seq_x, pad_width=pad_width, mode="constant", constant_values=0
            )

        return seq_x


if __name__ == "__main__":
    base_features = np.array(
        [
            [1, -1, 1, 1, 1, 1, -1],  # pkt_dir_seq
            [1200, 1190, 1180, 1170, 1160, 1150, 1140],  # pkt_len_seq
            [0, 115135, 115158, 115177, 115359, 233595, 233616],  # pkt_usec_seq
            # ...
        ]
    )
    features = np.stack([base_features, base_features + 1000], axis=0)
    args = {
        "simulate_nagle": True,
        "simulate_packet_shift": False,
        "simulate_packet_loss": False,
        # "simulate_packet_duplication": True,
        "max_rate": 0.404,
        "max_rtt": 0.011,
        "target_seq_len": 32,
    }
    config = TCPAugmentationConfig(seed=None, **args)  # type: ignore
    simulator = TCPSequenceSimulator(config, features)
    assert simulator.data is not None
    res = simulator.augment_tcp_sequence(simulator.data[0])
    print(f"simulator.data[0]: {simulator.data[0]}")
    print(f"res: {res}")
