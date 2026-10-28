"""Export privacy/accuracy tests use synthetic private fixtures only."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("export_pilot_status", ROOT / "scripts/export_pilot_status.py")
exporter = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = exporter
SPEC.loader.exec_module(exporter)

PRIVATE_MARKER = "PRIVATE_FIXTURE_CONTENT_NEVER_EXPORT"


def named_fixture():
    return {"model": "gemini-3.5-flash-lite", "api_calls_this_run": 1,
            "request_statuses": {"success": 1, "failed": 1, "pending": 2},
            "selection": {"selected_documents": 2, "input_documents": 20, "source": PRIVATE_MARKER},
            "stop_reason": f"Provider HTTP 429: {PRIVATE_MARKER}",
            "observations": {PRIVATE_MARKER: {"concepts": {
                PRIVATE_MARKER: {"score": .4, "evidence": [PRIVATE_MARKER], "reason": PRIVATE_MARKER},
                "unknown": {"score": None, "evidence": [], "reason": PRIVATE_MARKER}},
                "perspectives_by_batch": [PRIVATE_MARKER]}},
            "profiles": [], "raw_provider_output": PRIVATE_MARKER, "api_key": PRIVATE_MARKER}


def embedding_fixture():
    return {"model": "gemini-embedding-2", "dimensions": 768, "api_calls_this_run": 1,
            "request_statuses": {"success": 1}, "selection": {"selected_documents": 1},
            "stop_reason": None, "observations": {PRIVATE_MARKER: {"vector": [1.0] + [0.0] * 767,
             "provenance": {"source": PRIVATE_MARKER, "url": PRIVATE_MARKER}}}, "profiles": []}


class PilotStatusTests(unittest.TestCase):
    def test_export_contains_only_allowlisted_aggregates_not_private_fields(self):
        result = exporter.export_status(named_fixture(), embedding_fixture(), generated_at="2026-10-28T12:00:00+00:00")
        raw = json.dumps(result)
        self.assertNotIn(PRIVATE_MARKER, raw)
        self.assertNotIn('"score"', raw)
        self.assertNotIn('"vector"', raw)
        self.assertNotIn('"api_key"', raw)
        self.assertFalse(result["included_in_atlas"])
        named = result["runs"][0]
        self.assertEqual(named["status"], "partial")
        self.assertEqual(named["stop_category"], "provider_quota")
        self.assertEqual(named["documents_with_accepted_output"], 1)
        self.assertEqual(named["concept_observations_with_scores"], 1)
        self.assertEqual(named["concept_observations_unknown"], 1)
        self.assertEqual(named["scope"], "unassigned_calibration")
        embedded = result["runs"][1]
        self.assertEqual(embedded["dimensions"], 768)
        self.assertEqual(embedded["status"], "complete")

    def test_failure_pending_and_uncertain_never_display_as_complete(self):
        for states, expected in (({"failed": 1, "pending": 7}, "failed"),
                                 ({"pending": 8}, "pending"), ({"reserved": 1}, "uncertain"),
                                 ({}, "not_started")):
            value = named_fixture(); value["request_statuses"] = states; value["observations"] = {}
            self.assertEqual(exporter.summarize(value, "named_concepts")["status"], expected)

    def test_case_channels_are_counts_not_source_or_score_exports(self):
        value = named_fixture()
        channels = {"news": {"documents_selected": 3, "score": .7, "source_means": {PRIVATE_MARKER: .7}},
                    "official": {"documents_selected": 1, "score": .9}}
        value["profiles"] = [{"country": "CHN", "year": 2025, "concepts": {
            "one": {"channels": channels}, "two": {"channels": channels}}}]
        result = exporter.summarize(value, "named_concepts")
        self.assertEqual(result["scope"], "country_case_calibration")
        self.assertEqual(result["country_periods"], [{"country": "CHN", "year": 2025,
          "selected_documents_by_channel": {"news": 3, "official": 1, "social": 0, "culture": 0}}])
        self.assertNotIn(PRIVATE_MARKER, json.dumps(result))

    def test_embedding_cases_export_no_centroids_or_account_names(self):
        value = embedding_fixture()
        value["profiles"] = [{"country": "UKR", "year": 2025,
            "availability": {"social": {"documents_selected": 2, "publishers_observed": 1}},
            "channels": {"social": {"vector": [1] * 768, "publisher_means": {PRIVATE_MARKER: [1] * 768}}}}]
        result = exporter.summarize(value, "document_embeddings")
        self.assertEqual(result["country_periods"][0]["selected_documents_by_channel"]["social"], 2)
        self.assertNotIn(PRIVATE_MARKER, json.dumps(result))
        self.assertNotIn('"vector"', json.dumps(result))

    def test_unknown_country_metadata_is_suppressed_and_unassigned_is_not_a_case(self):
        value = named_fixture()
        value["profiles"] = [{"country": "UNASSIGNED", "year": 2025},
                             {"country": PRIVATE_MARKER, "year": 2025}]
        result = exporter.summarize(value, "named_concepts")
        self.assertEqual(result["country_periods"], [])
        self.assertEqual(result["omitted_country_period_count"], 1)
        self.assertNotIn(PRIVATE_MARKER, json.dumps(result))

    def test_malformed_counts_models_or_vector_shapes_fail_closed(self):
        variants = []
        for invalid in (-1, True, float("nan"), PRIVATE_MARKER):
            value = named_fixture(); value["api_calls_this_run"] = invalid; variants.append((value, "named_concepts"))
        value = named_fixture(); value["model"] = PRIVATE_MARKER; variants.append((value, "named_concepts"))
        value = named_fixture(); value["request_statuses"][PRIVATE_MARKER] = 1; variants.append((value, "named_concepts"))
        value = embedding_fixture(); value["observations"][PRIVATE_MARKER]["vector"] = [1]; variants.append((value, "document_embeddings"))
        for value, kind in variants:
            with self.assertRaises(exporter.ExportError) as error:
                exporter.summarize(value, kind)
            self.assertNotIn(PRIVATE_MARKER, str(error.exception))

    def test_missing_artifacts_are_not_invented_and_raw_summaries_are_rejected(self):
        result = exporter.export_status(embedding_results=embedding_fixture())
        self.assertEqual([run["pipeline"] for run in result["runs"]], ["document_embeddings"])
        with self.assertRaises(exporter.ExportError):
            exporter.export_status()
        value = named_fixture(); del value["observations"]
        with self.assertRaises(exporter.ExportError):
            exporter.export_status(text_results=value)

    def test_stop_messages_are_categories_never_raw_provider_details(self):
        self.assertEqual(exporter.stop_category(f"HTTP 503 {PRIVATE_MARKER}"), "provider_error")
        self.assertEqual(exporter.stop_category(f"Per-run request cap reached {PRIVATE_MARKER}"), "run_request_cap")
        self.assertEqual(exporter.stop_category(PRIVATE_MARKER), "validation_or_execution_stop")

    def test_multiple_corpora_remain_separate_snapshots(self):
        country = named_fixture()
        country["profiles"] = [{"country": "IND", "year": 2025, "concepts": {}}]
        result = exporter.export_status([named_fixture(), country], [embedding_fixture()])
        self.assertEqual(len(result["runs"]), 3)
        self.assertEqual([run["scope"] for run in result["runs"]],
                         ["unassigned_calibration", "country_case_calibration", "unassigned_calibration"])
        self.assertEqual(len({run["id"] for run in result["runs"]}), 3)
        self.assertNotIn(PRIVATE_MARKER, json.dumps(result))


if __name__ == "__main__":
    unittest.main()
