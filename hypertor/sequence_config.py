"""Shared sequence-length validation and resolution for HyperTor."""

MIN_SEQUENCE_LENGTH = 16
MAX_SEQUENCE_LENGTH = 1024
DEFAULT_SEQUENCE_LENGTH = 32
DEFAULT_AUGMENTATION_SEQUENCE_LENGTH = 32


def resolve_sequence_length(
    seqlen=None,
    flows_shape=(3, DEFAULT_SEQUENCE_LENGTH),
    augmentation_target=DEFAULT_AUGMENTATION_SEQUENCE_LENGTH,
):
    """Resolve the canonical packet sequence length.

    ``--seqlen`` is authoritative.  For backwards compatibility, an explicitly
    customized ``flows_shape`` width or ``tcpsim_target_seq_len`` is honored when
    ``--seqlen`` is omitted.  Conflicting non-default legacy values are rejected
    instead of silently resizing/interpolating the sequence.
    """
    shape = tuple(int(value) for value in flows_shape)
    if len(shape) < 2:
        raise ValueError(f"flows_shape must include height and width, got {shape!r}")
    shape_len = shape[1]
    aug_len = int(augmentation_target)

    if seqlen is not None:
        value = int(seqlen)
        if shape_len not in (DEFAULT_SEQUENCE_LENGTH, value):
            raise ValueError(
                f"--seqlen={value} conflicts with --flows_shape width={shape_len}"
            )
        if aug_len not in (DEFAULT_AUGMENTATION_SEQUENCE_LENGTH, value):
            raise ValueError(
                f"--seqlen={value} conflicts with --tcpsim_target_seq_len={aug_len}"
            )
    else:
        if (
            shape_len != DEFAULT_SEQUENCE_LENGTH
            and aug_len != DEFAULT_AUGMENTATION_SEQUENCE_LENGTH
            and shape_len != aug_len
        ):
            raise ValueError(
                "Conflicting sequence lengths: flows_shape width="
                f"{shape_len}, tcpsim_target_seq_len={aug_len}; pass --seqlen"
            )
        if shape_len != DEFAULT_SEQUENCE_LENGTH:
            value = shape_len
        elif aug_len != DEFAULT_AUGMENTATION_SEQUENCE_LENGTH:
            value = aug_len
        else:
            value = DEFAULT_SEQUENCE_LENGTH

    if not MIN_SEQUENCE_LENGTH <= value <= MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"seqlen must be in [{MIN_SEQUENCE_LENGTH}, {MAX_SEQUENCE_LENGTH}], got {value}"
        )
    return value
