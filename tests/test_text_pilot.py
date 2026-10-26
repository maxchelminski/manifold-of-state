"""Offline contract tests. All model outputs here are synthetic test fixtures."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("text_pilot", ROOT / "scripts/text_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pilot
SPEC.loader.exec_module(pilot)


def document(identifier="one", source="Outlet A", text="People explicitly trust their neighbors.", channel="news", country="TEST"):
    return {"id": identifier, "country": country, "year": 2020, "source": source,
            "url": f"https://example.org/{identifier}", "published_at": "2020-06-01T12:00:00Z",
            "channel": channel, "text": text}


def fixture_response(concepts, text="People explicitly trust their neighbors.", score=0.5):
    return {"document_perspective": "Synthetic fixture narrator; no scientific observation.",
            "concepts": {c["id"]: {"score": score,
                "evidence": [text] if score is not None else [],
                "model_self_assessment": "medium" if score is not None else "insufficient",
                "reason": "Synthetic fixture for parser tests."} for c in concepts}}


class TextPilotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "documents.jsonl"
        self.input.write_text(json.dumps(document()) + "\n", encoding="utf-8")
        self.config = pilot.load_config(ROOT / "config/governance_concepts.json")
        self.concepts = self.config["concepts"][:2]

    def tearDown(self):
        self.temporary.cleanup()

    def args(self, *more):
        return pilot.parser().parse_args(["--input", str(self.input), "--cache-dir", str(self.directory / "cache"), *more])

    def env(self):
        return {"GEMINI_API_KEY": "unit-test-only-key", "GEMINI_FREE_TIER_CONFIRMED": "true",
                "GEMINI_PROJECT_ID": "unit-test-project", "GEMINI_LIMITS_MODEL": pilot.DEFAULT_MODEL,
                "GEMINI_PROJECT_RPM": "15", "GEMINI_PROJECT_RPD": "500", "GEMINI_PROJECT_TPM": "250000"}

    def test_default_preview_never_calls_provider_even_with_key(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        summary = pilot.run(self.args(), self.env(), transport)
        self.assertEqual(summary["api_calls"], 0)
        transport.assert_not_called()
        preview = json.loads((self.directory / "cache/text-preview.json").read_text(encoding="utf-8"))
        self.assertIn(document()["text"], preview["requests"][0]["prompt"])
        self.assertNotIn("unit-test-only-key", json.dumps(preview))

    def test_key_absence_free_flag_and_limit_mismatch_prevent_requests(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        for env in ({}, {**self.env(), "GEMINI_FREE_TIER_CONFIRMED": "false"},
                    {**self.env(), "GEMINI_LIMITS_MODEL": "other-model"},
                    {**self.env(), "GEMINI_PROJECT_TPM": ""}):
            with self.assertRaises(pilot.PilotError):
                pilot.run(self.args("--execute"), env, transport)
        transport.assert_not_called()

    def test_limits_use_smaller_local_and_project_values(self):
        _, limits = pilot.execution_config(pilot.DEFAULT_MODEL, self.env())
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (6, 450, 10000))
        _, limits = pilot.execution_config(pilot.DEFAULT_MODEL, {**self.env(), "GEMINI_PROJECT_RPD": "20"})
        self.assertEqual(limits.rpd, 20)

    def test_strict_json_range_and_exact_quotes(self):
        valid = fixture_response(self.concepts)
        self.assertEqual(pilot.validate_response(json.dumps(valid), document()["text"], self.concepts), valid)
        bad_cases = []
        for score in (-0.1, 1.1, True, float("nan")):
            item = deepcopy(valid); item["concepts"][self.concepts[0]["id"]]["score"] = score; bad_cases.append(json.dumps(item))
        item = deepcopy(valid); item["concepts"][self.concepts[0]["id"]]["evidence"] = ["An invented quote."]; bad_cases.append(json.dumps(item))
        item = deepcopy(valid); del item["concepts"][self.concepts[0]["id"]]; bad_cases.append(json.dumps(item))
        bad_cases.extend(["```json\n" + json.dumps(valid) + "\n```", '{"document_perspective":"a","document_perspective":"b","concepts":{}}'])
        for raw in bad_cases:
            with self.assertRaises(pilot.PilotError):
                pilot.validate_response(raw, document()["text"], self.concepts)

    def test_unknown_is_not_zero(self):
        unknown = pilot.validate_response(json.dumps(fixture_response(self.concepts, score=None)), document()["text"], self.concepts)
        zero = pilot.validate_response(json.dumps(fixture_response(self.concepts, score=0)), document()["text"], self.concepts)
        key = self.concepts[0]["id"]
        self.assertIsNone(unknown["concepts"][key]["score"])
        self.assertEqual(zero["concepts"][key]["score"], 0)
        bad = fixture_response(self.concepts, score=0); bad["concepts"][key]["evidence"] = []
        with self.assertRaises(pilot.PilotError):
            pilot.validate_response(json.dumps(bad), document()["text"], self.concepts)

    def test_identity_changes_with_prompt_model_content_and_rubric(self):
        doc = pilot.read_documents(self.input)[0]
        base = pilot.request_identity(doc, self.config, self.concepts, pilot.DEFAULT_MODEL, 2048)
        variants = [pilot.request_identity(doc, self.config, self.concepts, pilot.DEFAULT_MODEL, 2048, "next-version"),
                    pilot.request_identity(doc, self.config, self.concepts, "gemma-4-31b-it", 2048),
                    pilot.request_identity({**doc, "text": "New text."}, self.config, self.concepts, pilot.DEFAULT_MODEL, 2048),
                    pilot.request_identity(doc, {**self.config, "version": "2"}, self.concepts, pilot.DEFAULT_MODEL, 2048)]
        self.assertTrue(all(identity != base for identity in variants))

    def test_gemma_omits_provider_schema_but_gemini_has_it(self):
        gemini = pilot.provider_body("test", self.concepts, pilot.DEFAULT_MODEL, 2048)
        gemma = pilot.provider_body("test", self.concepts, "gemma-4-31b-it", 2048)
        self.assertIn("responseJsonSchema", gemini["generationConfig"])
        self.assertNotIn("responseJsonSchema", gemma["generationConfig"])
        self.assertNotIn("responseMimeType", gemma["generationConfig"])

    def test_dedup_and_source_caps_before_sampling(self):
        docs = [document("a", "Outlet A", "Repeated content."), document("b", "Outlet B", " repeated  CONTENT. "),
                document("c", "Outlet A", "Unique content one."), document("d", "Outlet A", "Unique content two."),
                document("e", "Outlet C", "A different source.")]
        self.input.write_text("\n".join(json.dumps(d) for d in docs), encoding="utf-8")
        selected, info = pilot.select_documents(pilot.read_documents(self.input), source_cap=2, max_documents=10)
        self.assertEqual(info["duplicates"], [{"id": "b", "representative": "a"}])
        self.assertEqual(len(info["source_cap_excluded"]), 1)
        self.assertEqual(sum(d["source_group"] == "outlet a" for d in selected), 2)

    def test_one_profile_balances_sources_then_channels_and_preserves_gaps(self):
        concept = self.concepts[0]
        config = {**self.config, "concepts": [concept],
                  "channel_weights": {channel: 0.25 for channel in pilot.CHANNELS}}
        docs, observations = [], {}
        # A prolific source has 9 documents, but receives the same source weight as B.
        for i in range(9):
            doc = {**document(str(i), "A"), "source_group": "a"}; docs.append(doc)
            observations[doc["id"]] = fixture_response([concept], score=1)
        for identifier, source, channel, score in [("b", "b", "news", 0), ("c", "c", "official", 0.2), ("d", "d", "social", None)]:
            doc = {**document(identifier, source, channel=channel), "source_group": source}; docs.append(doc)
            observations[identifier] = fixture_response([concept], score=score)
        profiles = pilot.aggregate_profile(docs, observations, config)
        self.assertEqual(len(profiles), 1)
        result = profiles[0]["concepts"][concept["id"]]
        self.assertAlmostEqual(result["channels"]["news"]["score"], 0.5)
        self.assertAlmostEqual(result["score"], 0.35)
        self.assertEqual(result["observed_channel_weight"], 0.5)
        self.assertEqual(result["channels"]["news"]["documents_scored"], 10)
        self.assertEqual(result["channels"]["news"]["sources_scored"], 2)
        self.assertAlmostEqual(result["channels"]["news"]["source_disagreement_sd"], 0.5)
        self.assertEqual(result["channels"]["social"]["documents_unknown"], 1)
        self.assertIsNone(result["channels"]["culture"]["score"])

    def test_calibration_keeps_channels_separate_until_weights_are_chosen(self):
        self.assertIsNone(self.config["channel_weights"])
        concept = self.concepts[0]
        config = {**self.config, "concepts": [concept]}
        docs, observations = [], {}
        for identifier, channel, score in [("a", "news", 0.1), ("b", "official", 0.9)]:
            docs.append({**document(identifier, channel=channel), "source_group": identifier})
            observations[identifier] = fixture_response([concept], score=score)
        profile = pilot.aggregate_profile(docs, observations, config)[0]
        result = profile["concepts"][concept["id"]]
        self.assertEqual(profile["status"], "awaiting_channel_weights")
        self.assertIsNone(result["score"])
        self.assertIsNone(result["combined_score"])
        self.assertIsNone(result["effective_channel_weights"])
        self.assertIsNone(result["observed_channel_weight"])
        self.assertEqual(result["channels"]["news"]["score"], 0.1)
        self.assertEqual(result["channels"]["official"]["score"], 0.9)

    def test_missing_or_invalid_channel_weights_do_not_get_implicit_defaults(self):
        for value in ("missing", {}, [], {"news": 1}, {channel: 0.1 for channel in pilot.CHANNELS}):
            config = deepcopy(self.config)
            if value == "missing":
                del config["channel_weights"]
            else:
                config["channel_weights"] = value
            path = self.directory / "invalid-config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(pilot.PilotError):
                pilot.load_config(path)

    def test_unassigned_never_becomes_a_national_profile(self):
        docs = [{**document(country="UNASSIGNED"), "source_group": "a"}]
        self.assertEqual(pilot.aggregate_profile(docs, {}, self.config), [])

    def test_pacific_daily_limit_and_pending_attempt_survive_resume(self):
        epoch = datetime(2026, 10, 26, 6, 59, tzinfo=timezone.utc).timestamp()
        self.assertEqual(pilot.pacific_day(epoch), "2026-10-25")
        self.assertEqual(pilot.pacific_day(epoch + 60), "2026-10-26")
        path = self.directory / "ledger.json"
        limits = pilot.Limits("project", "model", 2, 1, 1000)
        ledger = pilot.RequestLedger(path, limits, now=lambda: epoch)
        ledger.reserve("first", 100)
        reloaded = pilot.RequestLedger(path, limits, now=lambda: epoch)
        with self.assertRaises(pilot.QuotaStop):
            reloaded.reserve("second", 100)
        tomorrow = pilot.RequestLedger(path, limits, now=lambda: epoch + 61)
        tomorrow.reserve("next-day", 100)

    def test_minute_token_guard_waits_before_reservation(self):
        current = [1000000000.0]
        waits = []
        def sleep(seconds):
            waits.append(seconds); current[0] += seconds
        ledger = pilot.RequestLedger(self.directory / "minute.json", pilot.Limits("p", "m", 6, 10, 1000), now=lambda: current[0], sleep=sleep)
        ledger.reserve("a", 600)
        ledger.reserve("b", 600)
        self.assertGreaterEqual(sum(waits), 60)
        self.assertTrue(all(wait <= 59 for wait in waits))
        with self.assertRaises(pilot.QuotaStop):
            ledger.reserve("too-big", 1001)

    def test_successful_checkpoints_resume_without_new_calls(self):
        config = {**self.config, "concepts": self.concepts}
        config_path = self.directory / "config.json"; config_path.write_text(json.dumps(config), encoding="utf-8")
        raw = fixture_response(self.concepts)
        transport = Mock(return_value={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(raw)}]}}],
                                       "modelVersion": "test-fixture", "usageMetadata": {"totalTokenCount": 100}})
        args = self.args("--execute", "--config", str(config_path), "--tpm", "50000")
        first = pilot.run(args, self.env(), transport)
        second = pilot.run(args, self.env(), transport)
        self.assertEqual(first["api_calls_this_run"], 1)
        self.assertEqual(second["api_calls_this_run"], 0)
        self.assertEqual(transport.call_count, 1)

    def test_429_stops_immediately_and_records_failure(self):
        transport = Mock(side_effect=pilot.ProviderError(429))
        result = pilot.run(self.args("--execute", "--tpm", "50000"), self.env(), transport)
        self.assertEqual(transport.call_count, 1)
        self.assertIn("429", result["stop_reason"])
        self.assertEqual(result["request_statuses"]["failed"], 1)
        self.assertGreater(result["request_statuses"]["pending"], 0)
        stored = json.loads((self.directory / "cache/text-pilot-results.json").read_text(encoding="utf-8"))
        for concept in stored["profiles"][0]["concepts"].values():
            self.assertIsNone(concept["score"])

    def test_env_loader_does_not_override_or_execute(self):
        path = self.directory / ".env"
        path.write_text("GEMINI_API_KEY='new-key'\nTEXT=$(not-a-command)\n", encoding="utf-8")
        environ = {"GEMINI_API_KEY": "existing-key"}
        pilot.load_env(path, environ)
        self.assertEqual(environ["GEMINI_API_KEY"], "existing-key")
        self.assertEqual(environ["TEXT"], "$(not-a-command)")


if __name__ == "__main__":
    unittest.main()
