import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return yaml.safe_load((ROOT / path).read_text())


class AzureConfigTests(unittest.TestCase):
    def test_pilot_reserves_test_data_and_limits_work(self):
        pilot = load("azure/jobs/smoke.yaml")
        self.assertNotIn("--evaluate-test", pilot["command"])
        self.assertEqual(pilot["inputs"]["epochs"], 2)
        self.assertEqual(pilot["resources"]["instance_count"], 1)

    def test_scaling_jobs_change_only_topology_and_display_name(self):
        one, two = [load(f"azure/jobs/{name}.yaml") for name in ("baseline", "ddp")]
        self.assertEqual(one.pop("resources"), {"instance_count": 1})
        self.assertEqual(two.pop("resources"), {"instance_count": 2})
        one.pop("display_name")
        two.pop("display_name")
        self.assertEqual(one, two)
        self.assertEqual(two["distribution"]["process_count_per_instance"], 1)

    def test_sweep_reserves_test_set_and_limits_cost(self):
        sweep = load("azure/jobs/sweep.yaml")
        cluster = load("azure/compute.yaml")
        self.assertNotIn("--evaluate-test", sweep["trial"]["command"])
        self.assertEqual(sweep["objective"]["primary_metric"], "validation_rmse")
        self.assertEqual(cluster["min_instances"], 0)
        self.assertEqual(cluster["max_instances"], 2)
        self.assertLessEqual(sweep["limits"]["max_concurrent_trials"], cluster["max_instances"])
        self.assertLessEqual(sweep["limits"]["max_total_trials"], 6)
        self.assertEqual(sweep["trial"]["resources"]["instance_count"], 1)
