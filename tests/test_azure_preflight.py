import subprocess
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from pathlib import Path

from tools.azure_preflight import failure_message, preflight, quota_category


class AzurePreflightTests(unittest.TestCase):
    def account(self, state="Enabled"):
        return {"id": "00000000-0000-0000-0000-000000000001", "name": "fixture", "state": state}

    def quotas(self, limit=4, used=0):
        return {"value": [
            {"name": {"value": "regional", "localizedValue": "Localized regional quota"},
             "type": "Microsoft.MachineLearningServices/dedicatedCores/usages", "currentValue": used, "limit": limit},
            {"name": {"value": "Standard DSv2 Family Cluster Dedicated vCPUs", "localizedValue": "Localized family quota"},
             "type": "Microsoft.MachineLearningServices/vmFamily/usages", "currentValue": used, "limit": limit}]}

    def test_unregistered_provider_stops_before_quota_query(self):
        with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "NotRegistered"}]) as azure, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(SystemExit, "az provider register"):
                preflight("westeurope")
        self.assertEqual(azure.call_count, 2)
        self.assertFalse(any(call.args[0][0] == "rest" for call in azure.call_args_list))

    def test_four_free_cores_pass_and_identifiers_are_not_printed(self):
        with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "Registered"}, self.quotas()]), redirect_stdout(StringIO()) as output:
            preflight("westeurope")
        self.assertNotIn(self.account()["id"], output.getvalue())
        self.assertIn('"available": 4', output.getvalue())

    def test_allocated_cores_reduce_available_quota(self):
        with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "Registered"}, self.quotas(limit=4, used=1)]), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(SystemExit, "Insufficient quota"):
                preflight("westeurope")

    def test_nested_quota_service_error_has_targeted_recovery(self):
        error = subprocess.CalledProcessError(1, ["az", "rest"], stderr='ERROR: {"message":"Subscription is not found in Quota service", "innerError":{"code":"SubscriptionNotFoundError"}}')
        message = failure_message(error)
        self.assertIn("Microsoft.MachineLearningServices --wait", message)
        self.assertIn("Microsoft.Quota --wait", message)
        self.assertIn("contact Azure support", message)
        self.assertIn("does not establish", message)

    def test_disabled_subscription_stops_before_provider_query(self):
        with patch("tools.azure_preflight.azure_json", return_value=self.account("Disabled")) as azure, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(SystemExit, "not enabled"):
                preflight("westeurope")
        self.assertEqual(azure.call_count, 1)

    def test_generic_type_labels_use_explicit_quota_names(self):
        quota = self.quotas()
        quota["value"][0]["name"] = {"value": "Total Dedicated Regional vCPUs"}
        quota["value"][1]["name"] = {"value": "Standard_DS_v2_Family_Cluster_Dedicated_vCPUs"}
        for entry in quota["value"]:
            entry["type"] = "Microsoft.MachineLearningServices/locations/usages"
        with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "Registered"}, quota]), redirect_stdout(StringIO()) as output:
            preflight("westeurope")
        self.assertIn('"status": "sufficient"', output.getvalue())

    def test_empty_azure_result_is_unknown_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "quota.json"
            with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "Registered"}, {"value": []}]), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(SystemExit, "unknown, not confirmed zero"):
                    preflight("westeurope", output=report)
            result = json.loads(report.read_text())
            self.assertEqual(result["status"], "unresolved")
            self.assertEqual(result["returned_entry_count"], 0)

    def test_unmatched_entries_are_saved_without_resource_ids(self):
        quota = {"value": [{"name": {"value": "Unfamiliar quota label"}, "type": "new/type",
                            "limit": 12, "currentValue": 2, "id": "/subscriptions/" + self.account()["id"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "quota.json"
            with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "Registered"}, quota]), redirect_stdout(StringIO()) as output:
                with self.assertRaisesRegex(SystemExit, "could not both be identified"):
                    preflight("westeurope", output=report)
            self.assertNotIn(self.account()["id"], report.read_text() + output.getvalue())
            self.assertEqual(json.loads(report.read_text())["returned_quota_entries"][0]["limit"], 12)

    def test_pagination_collects_family_quota_from_second_page(self):
        quota = self.quotas()["value"]
        next_url = ("https://management.azure.com/subscriptions/" + self.account()["id"]
                    + "/providers/Microsoft.MachineLearningServices/locations/westeurope/usages?api-version=2025-12-01&skiptoken=next")
        responses = [self.account(), {"registrationState": "Registered"},
                     {"value": quota[:1], "nextLink": next_url}, {"value": quota[1:]}]
        with patch("tools.azure_preflight.azure_json", side_effect=responses) as azure, redirect_stdout(StringIO()):
            preflight("westeurope")
        self.assertEqual(azure.call_count, 4)

    def test_workspace_and_low_priority_limits_do_not_supply_dedicated_quota(self):
        regional, family = self.quotas()["value"]
        workspace = {**family, "id": "/subscriptions/fixture/resourceGroups/rg/providers/Microsoft.MachineLearningServices/workspaces/ws/usages/DSv2"}
        low_priority = {**family, "name": {"value": "Standard DSv2 Family Low-Priority vCPUs"}}
        responses = [self.account(), {"registrationState": "Registered"}, {"value": [regional, workspace, low_priority]}]
        with patch("tools.azure_preflight.azure_json", side_effect=responses), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(SystemExit, "could not both be identified"):
                preflight("westeurope")

    def test_two_regional_entries_do_not_replace_missing_family_quota(self):
        regional = self.quotas()["value"][0]
        responses = [self.account(), {"registrationState": "Registered"},
                     {"value": [regional, {**regional, "limit": 8}]}]
        with patch("tools.azure_preflight.azure_json", side_effect=responses), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(SystemExit, "could not both be identified"):
                preflight("westeurope")

    def test_observed_dsv2_cpu_and_ndsv2_gpu_are_distinct_families(self):
        regional = {"name": {"value": "TotalDedicatedCores", "localizedValue": "Total Cluster Dedicated Regional vCPUs"},
                    "type": "Microsoft.MachineLearningServices/totalDedicatedCores/usages", "currentValue": 0, "limit": 20}
        cpu = {"name": {"value": "standardDSv2Family", "localizedValue": "Standard DSv2 Family Cluster Dedicated vCPUs"},
               "type": "Microsoft.MachineLearningServices/vmFamily/dedicatedCores/usages", "currentValue": 0, "limit": 6}
        gpu = {**cpu, "name": {"value": "standardNDSv2Family", "localizedValue": "Standard NDSv2 Family Cluster Dedicated vCPUs"}, "limit": 0}
        self.assertEqual(quota_category(cpu), "dsv2_dedicated")
        self.assertIsNone(quota_category(gpu))
        with patch("tools.azure_preflight.azure_json", side_effect=[self.account(), {"registrationState": "Registered"}, {"value": [regional, cpu, gpu]}]), redirect_stdout(StringIO()) as output:
            preflight("westeurope")
        self.assertIn('"status": "sufficient"', output.getvalue())
        self.assertIn('"available": 6', output.getvalue())
