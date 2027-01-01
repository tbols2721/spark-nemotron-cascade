import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from cascade_reference import advance, oracle, plan, scan

ENTRY = Path(__file__).resolve().parents[1] / "cascade_reference.py"


class StorageTests(unittest.TestCase):
    def test_hand_calculated_payload(self):
        row = plan(1024)["payload_bytes"]
        self.assertEqual(row["all_parameter_weights"], 63_155_874_688)
        self.assertEqual(row["attention_kv"], 6_291_456)
        self.assertEqual(row["recurrent_ssm"], 48_234_496)
        self.assertEqual(row["convolution_history_hypothesis"], 1_130_496)
        self.assertEqual(row["sum_of_listed_payloads"], sum(list(row.values())[:-1]))

    def test_state_storage_constant_context_and_batch_scaling(self):
        a, b, c = [plan(n, batch=batch)["payload_bytes"]
                   for n, batch in [(1, 1), (1024, 1), (1024, 2)]]
        self.assertEqual(a["recurrent_ssm"], b["recurrent_ssm"])
        self.assertEqual(a["convolution_history_hypothesis"], b["convolution_history_hypothesis"])
        self.assertEqual(b["attention_kv"], 1024*a["attention_kv"])
        for field in ("attention_kv", "recurrent_ssm", "convolution_history_hypothesis"):
            self.assertEqual(c[field], 2*b[field])
        self.assertEqual(c["all_parameter_weights"], b["all_parameter_weights"])

    def test_precision_and_full_context(self):
        full = plan(1_048_576, weight_bits=4, kv_bytes=1)
        self.assertEqual(full["payload_bytes"]["all_parameter_weights"], 15_788_968_672)
        self.assertEqual(full["payload_bytes"]["attention_kv"], 3_221_225_472)
        self.assertEqual(full["hardware_fit"], "not_assessed")
        self.assertIn("quantization scales and metadata", full["excluded"])

    def test_bad_bounds(self):
        for args in [(0,), (1_048_577,), (True,), (1, 0), (1, 65), (1, 1, 3), (1, 1, 8, 3)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args)


class RecurrenceTests(unittest.TestCase):
    def test_known_two_step_result(self):
        self.assertEqual(advance((0, 0), (.5, .25), (1, -.5), 1), (1, -.5))
        self.assertEqual(scan((1, 2), (0, 0), (.5, .25), (1, -.5)), (2.5, -1.125))

    def test_chunk_boundary_and_empty(self):
        self.assertEqual(scan([], [3, 4], [1, 0], [1, 1]), (3, 4))
        example = oracle()
        self.assertEqual(example["one_pass_state"], (3.125, -1.4453125))
        self.assertEqual(example["one_pass_state"], example["chunked_state"])
        self.assertTrue(example["equal"])

    def test_invalid_vectors_and_nonfinite(self):
        for args in [
            ((1,), (.5,.2), (1,), 1), ((1,), (2,), (1,), 1),
            ((math.nan,), (.5,), (1,), 1), ((1,), (.5,), (1,), math.inf),
            ((1,), (.5,), (1e308,), 1e308), ((True,), (.5,), (1,), 1),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                advance(*args)
        with self.assertRaises(ValueError):
            scan([1]*4097, [0], [.5], [1])
        with self.assertRaises(ValueError):
            scan([], [0], [9], [1])


class CliTests(unittest.TestCase):
    def test_real_entrypoint(self):
        for args, expected in [(["plan","--tokens","1024"], "analytical_payload_estimate_not_measurement"),
                               (["oracle"], "synthetic_diagonal_ssm_not_model_output")]:
            result = subprocess.run([sys.executable, str(ENTRY), *args], capture_output=True,
                                    text=True, timeout=10, check=True)
            self.assertEqual(json.loads(result.stdout)["kind"], expected)
            self.assertEqual(result.stderr, "")

    def test_invalid_entrypoint(self):
        for args in [["plan","--tokens","0"], ["plan","--tokens","5000000"], ["oracle","--bad"]]:
            result = subprocess.run([sys.executable, str(ENTRY), *args], capture_output=True,
                                    text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
