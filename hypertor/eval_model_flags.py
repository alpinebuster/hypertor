"""HyperTor flags."""

from absl import flags

# `FLAGS.samples_cnn = FLAGS.eval_batch_size` in `evaluate.py`
flags.DEFINE_integer("eval_batch_size", 200, "Number of samples when evaluating.")
flags.DEFINE_integer(
    "num_eval_batches", 16, "Number of batches to evaluate for the same task."
)
flags.DEFINE_integer("num_task_evals", 512, 'Number of different "tasks" to evaluate.')
flags.DEFINE_string("eval_datasets", "", "List of datasets to evaluate.")

flags.DEFINE_bool("eval_once", False, "Evaluate the final checkpoint once and write results.json.")
flags.DEFINE_integer("eval_seed", 2027, "Evaluation episode RNG seed.")
flags.DEFINE_bool(
    "profile_cost",
    False,
    "Whether to profile computational cost.",
)
flags.DEFINE_integer(
    "profile_episodes",
    100,
    "Number of measured profiling episodes.",
)
flags.DEFINE_integer(
    "profile_warmup",
    20,
    "Number of warmup episodes.",
)
