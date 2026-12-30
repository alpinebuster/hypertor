import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_experiments
from hypertor.core.common_ht import DatasetConfig
from hypertor.core.datasets import TaskGenerator


def test_adaptive_query_flag_forwarded_to_training_and_evaluation():
    args = run_experiments.parser().parse_args(["--adaptive-query", "--dry-run"])
    flags = run_experiments.base_flags(
        args, {}, run_experiments.Run("cicdarknet", 5, 30)
    )
    assert "--pcap_adaptive_query=true" in flags
    assert "--samples_cnn=120" in flags
    assert "--eval_batch_size=120" in flags


class ExperimentClassSelectionTests(unittest.TestCase):
    def test_global_class_sets(self):
        expected = [0, 1, 2, 3, 5, 6, 7]
        self.assertEqual(run_experiments.parse_label_spec("0-3,5-7"), expected)
        self.assertEqual(run_experiments.LABELS["safesurf2025"], "0-3,5-7")
        self.assertEqual(run_experiments.LABELS["sc"], "0-3,5-7")
        self.assertEqual(run_experiments.LABELS["cicdarknet"], "0-7")
        self.assertEqual(run_experiments.LABELS["tcub"], "0-7")

    def test_run_experiments_defaults_to_dataset_class_count(self):
        args = run_experiments.parser().parse_args(["--dry-run"])
        sc_flags = run_experiments.base_flags(
            args, {}, run_experiments.Run("sc", 5, 30)
        )
        cic_flags = run_experiments.base_flags(
            args, {}, run_experiments.Run("cicdarknet", 5, 30)
        )
        self.assertIn("--num_labels=7", sc_flags)
        self.assertIn("--num_labels=8", cic_flags)

    def test_run_experiments_default_aug_budget_means_all_training_tcp_flows(self):
        args = run_experiments.parser().parse_args(["--dry-run"])
        flags = run_experiments.base_flags(
            args, {}, run_experiments.Run("sc", 5, 32, aug="SimAll")
        )
        self.assertIn("--simulation_samples_perclass=0", flags)
        self.assertIn("--simulate_packet_duplication=false", flags)

    def test_run_experiments_does_not_add_commands_file_generator(self):
        parser = run_experiments.parser()
        option_strings = {
            option for action in parser._actions for option in action.option_strings
        }
        self.assertNotIn("--commands-file", option_strings)
        source = (ROOT / "scripts/run_experiments.py").read_text(encoding="utf-8")
        self.assertNotIn("render_batch_commands", source)
        self.assertNotIn("write_batch_commands", source)

    def test_p2p_is_rejected_for_safesurf_and_sc(self):
        for dataset in ("safesurf2025", "sc"):
            with self.subTest(dataset=dataset):
                with self.assertRaisesRegex(ValueError, "no P2P"):
                    run_experiments.validate_dataset_labels(
                        dataset, run_experiments.parse_label_spec("0-7")
                    )

    def test_episode_labels_are_contiguous_and_keep_global_classes(self):
        global_ids = [0, 1, 2, 3, 5, 6, 7]
        data = {
            global_id: np.full((2, 1, 1), global_id, dtype=np.float32)
            for global_id in global_ids
        }
        generator = TaskGenerator(
            DatasetConfig(dataset_name="sc"),
            data,
            num_labels=7,
            always_same_labels=True,
            use_label_subset=global_ids,
        )
        _, labels, classes = generator._samples_labels(
            lambda: iter((global_id, 1) for global_id in global_ids)
        )
        self.assertEqual(np.concatenate(labels).tolist(), list(range(7)))
        self.assertEqual(np.concatenate(classes).tolist(), global_ids)

    def test_all_active_comparison_launchers_use_shared_class_policy(self):
        launchers = (
            "data/exps/LEXNet/run_lexnet_all.sh",
            "data/exps/MAML/run_maml_all.sh",
            "data/exps/MetaRockETC/run_metarocketc_all.sh",
            "data/exps/ProtoNet/run_protonet_all.sh",
            "data/exps/NetMamba/run_netmamba_byte_all.sh",
            "data/exps/NetMambaPlus/run_netmambaplus_all.sh",
        )
        for relative in launchers:
            with self.subTest(launcher=relative):
                source = (ROOT / relative).read_text(encoding="utf-8")
                self.assertIn("_class_policy.sh", source)
                self.assertIn('experiment_global_labels "$dataset"', source)
                self.assertTrue(
                    '--labels "$class_labels"' in source
                    or '--train-labels "$class_labels"' in source
                )

    def test_shell_policy_outputs_expected_global_ids(self):
        helper = ROOT / "data/exps/_class_policy.sh"
        script = (
            f'source "{helper}"; '
            "for d in cicdarknet tcub safesurf2025 sc; do "
            'printf "%s=%s\\n" "$d" "$(experiment_global_labels "$d")"; '
            "done"
        )
        result = subprocess.run(
            ["bash", "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "cicdarknet=0-7",
                "tcub=0-7",
                "safesurf2025=0-3,5-7",
                "sc=0-3,5-7",
            ],
        )

    def test_all_datasets_use_their_documented_pcap_roots(self):
        expected = {
            "cicdarknet": "ISCX-Tor-NonTor-2017/TOR",
            "tcub": "darknet-dataset-2020/tor",
            "safesurf2025": "SafeSurf-Darknet-2025/Tor",
            "sc": "SC/TOR",
        }
        self.assertEqual(run_experiments.DATA_PATHS, expected)
        args = run_experiments.parser().parse_args(["--dry-run"])
        for dataset, relative_path in expected.items():
            with self.subTest(dataset=dataset):
                run = run_experiments.Run(dataset, 5, 32)
                pcap, *_ = run_experiments.path_for(args, {}, run)
                self.assertEqual(pcap, (ROOT / "data/_traces/_raw" / relative_path).resolve())
                custom_path = ROOT / "custom-pcaps" / dataset
                pcap, *_ = run_experiments.path_for(args, {dataset: {"pcap": str(custom_path)}}, run)
                self.assertEqual(pcap, custom_path.resolve())
        for relative in (
            "data/exps/LEXNet/run_lexnet_all.sh",
            "data/exps/MAML/run_maml_all.sh",
            "data/exps/MetaRockETC/run_metarocketc_all.sh",
            "data/exps/ProtoNet/run_protonet_all.sh",
            "data/exps/NetMamba/run_netmamba_byte_all.sh",
            "data/exps/NetMambaPlus/run_netmambaplus_all.sh",
        ):
            source = (ROOT / relative).read_text(encoding="utf-8")
            for dataset, relative_path in expected.items():
                with self.subTest(launcher=relative, dataset=dataset):
                    self.assertIn(f"{dataset})", source)
                    self.assertIn(f'$DATA_ROOT/_traces/_raw/{relative_path}"', source)


if __name__ == "__main__":
    unittest.main()
