import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import metarocketc_tor
from feature_views import metarocketc_feature_view


class MeTaRockETCFeatureViewTests(unittest.TestCase):
    def test_signed_packet_length_and_iat_are_built_from_raw_fields(self):
        raw = np.zeros((15, 5), dtype=np.float64)
        raw[0, :4] = [1, -1, 1, -1]
        raw[1, :4] = [100, 200, 300, 400]
        # Deliberately out of order; the transform must sort packet columns.
        raw[2, :4] = [300, 100, 500, 500]

        actual = metarocketc_feature_view(raw, 6)
        expected = np.asarray(
            [
                [-200, 100, 300, -400, 0, 0],
                [0.0, 0.0002, 0.0002, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)

    def test_truncation_uses_earliest_packets_after_ordering(self):
        raw = np.zeros((3, 4), dtype=np.float64)
        raw[0] = [1, -1, 1, -1]
        raw[1] = [10, 20, 30, 40]
        raw[2] = [30, 10, 20, 40]

        actual = metarocketc_feature_view(raw, 2)
        np.testing.assert_array_equal(actual[0], [-20, 30])
        np.testing.assert_allclose(actual[1], [0.0, 0.00001], atol=1e-9)

    def test_empty_flow_is_zero_padded(self):
        actual = metarocketc_feature_view(np.zeros((15, 0)), 4)
        np.testing.assert_array_equal(actual, np.zeros((2, 4), dtype=np.float32))

    def test_non_finite_raw_packet_metadata_is_rejected(self):
        raw = np.zeros((3, 1), dtype=np.float64)
        raw[0, 0] = 1
        raw[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            metarocketc_feature_view(raw, 4)


class NativeFlowBuilderTests(unittest.TestCase):
    def test_raw_flow_builder_emits_native_two_channel_arrays(self):
        args = SimpleNamespace(
            nagle=True,
            shift=False,
            loss=False,
            duplication=False,
            seq_len=40,
            drop_seq_len=5,
            tcp_config_json=None,
            simulation_seeds=[2026, 2026],
            simulation_samples_perclass=0,
        )
        clean_config = metarocketc_tor.build_tcp_augmentation(args, False)
        raw = np.zeros((metarocketc_tor.pc.LEN_FEATURES, 4), dtype=np.float64)
        raw[0] = [1, -1, 1, -1]
        raw[1] = [100, 200, 300, 400]
        raw[2] = [0, 100_000, 300_000, 400_000]

        with mock.patch.object(
            metarocketc_tor.pc,
            "_load_sequence_and_protocol",
            return_value=(raw, 6),
        ):
            arrays, provenance, counts = metarocketc_tor._metarocketc_build_arrays(
                {0: [(Path("/tmp/raw.db"), 1, "/tmp/raw.pcap")]},
                clean_config,
                metarocketc_tor.TCPSequenceSimulator,
            )

        self.assertEqual(arrays[0].shape, (1, 1, 2, 40))
        np.testing.assert_allclose(
            arrays[0][0, 0, :, :4],
            [[100, -200, 300, -400], [0, 0.1, 0.2, 0.1]],
            atol=1e-6,
        )
        self.assertEqual(len(provenance["base_id_0"]), 1)
        self.assertEqual(counts["0"]["augmented"], 0)

    def test_traffic_profile_defaults_match_upstream_alfa_config(self):
        args = metarocketc_tor.parser().parse_args(["--device", "cpu"])
        self.assertEqual(args.seq_len, 40)
        self.assertEqual(args.n_way, 5)
        self.assertEqual(args.k_shot, 5)
        self.assertEqual(args.q_query, 15)
        self.assertEqual(args.channels, 128)
        self.assertEqual(args.num_stages, 4)
        self.assertEqual(args.num_features, 50000)
        self.assertEqual(args.inner_steps, 5)
        self.assertEqual(args.task_num, 2)
        self.assertEqual(args.train_steps, 10000)
        self.assertEqual(args.iterations_per_epoch, 100)
        self.assertEqual(args.eval_episodes, 50)
        self.assertTrue(args.alfa)
        self.assertEqual(args.min_meta_lr, 0.001)
        self.assertFalse(args.adaptive_query)
        self.assertEqual(args.val_fraction, 0.25)
        self.assertEqual(args.val_every, 100)


if __name__ == "__main__":
    unittest.main()
