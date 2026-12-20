# Shared global class selection for the comparison datasets.
# These are global IDs from label_map.json; the model adapters already map
# selected classes to contiguous episode-local labels with enumerate().
experiment_global_labels() {
  case "$1" in
    cicdarknet|tcub) printf '%s' '0-7' ;;
    safesurf2025|sc) printf '%s' '0-3,5-7' ;;
    *)
      echo "Unsupported dataset for class policy: $1" >&2
      return 2
      ;;
  esac
}
