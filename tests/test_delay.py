from dataclasses import replace
from pathlib import Path
import unittest

import torch

from cp493.delay import modeled_federated_delay_seconds
from cp493.experiment import Config, DelayConfig, records
from cp493.scenario import Step


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class FederatedDelayTests(unittest.TestCase):
    def test_recorded_delay_counts_epochs_replay_and_mixed_dtype_upload(self):
        # Simulation assumptions chosen to give integer train, upload and aggregation times.
        resources = DelayConfig(
            client_cycles_per_presentation=[4, 1], client_cycles_per_second=[18, 34],
            upload_bits_per_second=[384, 128], aggregation_cycles_per_bit=2, server_cycles_per_second=768,
        )
        config = replace(Config.load(CONFIGS / "smoke.toml"), devices=2, rounds=2, samples_per_device=4,
                         local_epochs=2, batch_size=2, delay=resources)

        def model(inputs, classes):
            net = torch.nn.Linear(inputs, classes)  # 8 float32 weights and 2 float32 biases
            net.register_buffer("calibration", torch.ones(1, dtype=torch.float64))
            return net

        steps = [Step("stable", "original"), Step("sudden", "shifted", 1.0)]
        first, second = records(config, method="combined", model_factory=model,
                                schedule_factory=lambda _: steps, matched_practice_rounds={2})
        self.assertEqual([w["replay_presentations"] for w in first["client_update_work"]], [0, 0])
        # Two epochs over shards of 3 and 5. In round 2 each of the 4 / 6 batches
        # replays 3 / 4 examples. Each full state is 10 * 32 + 64 = 384 bits.
        self.assertEqual(second["client_update_work"], [
            {"ordinary_presentations": 6, "replay_presentations": 12, "uploaded_bits": 384},
            {"ordinary_presentations": 10, "replay_presentations": 24, "uploaded_bits": 384},
        ])
        self.assertEqual(second["teacher_presentations"], 36)
        self.assertEqual(second["adaptation_examples"], config.practice_examples)
        # A takes 4 + 1 s, B takes 1 + 3 s, and 768 uploaded bits take 2 s to aggregate.
        self.assertEqual(second["federated_delay_seconds"], 7.0)

    def test_delay_configuration_preserves_training_and_scheduling(self):
        timed = Config.load(CONFIGS / "smoke_delay.toml")
        original = Config.load(CONFIGS / "smoke.toml")
        self.assertEqual(replace(timed, delay=None), original)
        for row, baseline in zip(records(timed, method="combined"), records(original, method="combined"), strict=True):
            self.assertGreater(row.pop("federated_delay_seconds"), 0)
            self.assertEqual(len(row.pop("client_update_work")), timed.devices)
            self.assertEqual(row, baseline)
        with self.assertRaisesRegex(ValueError, "one entry per device"):
            replace(timed, devices=2)

    def test_slowest_train_plus_upload_then_aggregate_all_bits(self):
        clients = [
            (8, 3, 6, 10, 10),  # A trains for 4 s, then uploads for 1 s.
            (4, 2, 8, 90, 30),  # B trains for 1 s, then uploads for 3 s.
        ]
        delay = modeled_federated_delay_seconds(
            clients, aggregation_cycles_per_bit=2, server_cycles_per_second=100
        )
        self.assertEqual(delay, 7.0)  # 5 s for clients, then 2 s for 100 uploaded bits.

    def test_single_client_fractional_seconds(self):
        delay = modeled_federated_delay_seconds(
            [(3, 2, 4, 5, 4)], aggregation_cycles_per_bit=1, server_cycles_per_second=10
        )
        self.assertEqual(delay, 3.25)

    def test_zero_work(self):
        delay = modeled_federated_delay_seconds(
            [(0, 0, 1, 0, 1)], aggregation_cycles_per_bit=0, server_cycles_per_second=1
        )
        self.assertEqual(delay, 0.0)

    def test_requires_a_client(self):
        with self.assertRaises(ValueError):
            modeled_federated_delay_seconds([], aggregation_cycles_per_bit=0, server_cycles_per_second=1)

    def test_rates_must_be_finite_and_positive(self):
        for invalid in (0, -1, float("nan"), float("inf")):
            for compute, upload, server in ((invalid, 1, 1), (1, invalid, 1), (1, 1, invalid)):
                with self.subTest(compute=compute, upload=upload, server=server), self.assertRaises(ValueError):
                    modeled_federated_delay_seconds(
                        [(1, 1, compute, 1, upload)], aggregation_cycles_per_bit=1, server_cycles_per_second=server
                    )

    def test_negative_work_is_rejected(self):
        for n, c, bits, aggregation in ((-1, 1, 1, 1), (1, -1, 1, 1), (1, 1, -1, 1), (1, 1, 1, -1)):
            with self.subTest(n=n, c=c, bits=bits, aggregation=aggregation), self.assertRaises(ValueError):
                modeled_federated_delay_seconds(
                    [(n, c, 1, bits, 1)], aggregation_cycles_per_bit=aggregation, server_cycles_per_second=1
                )
