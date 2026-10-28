"""Offline-only tests. Every supplied vector is a synthetic test fixture, not data."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("embedding_pilot", ROOT / "scripts/embedding_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pilot
SPEC.loader.exec_module(pilot)


def fixture_document(identifier="one", source="Publisher A", channel="news", country="TEST"):
    return {"id": identifier, "country": country, "year": 2020, "source": source,
            "url": f"https://example.org/{identifier}", "published_at": "2020-06-01T12:00:00Z",
            "channel": channel, "text": f"Synthetic test document {identifier}; not an actual source."}


def fixture_vector(dimensions=768, coordinate=0):
    vector = [0.0] * dimensions
    vector[coordinate] = 2.0
    return vector


class EmbeddingPilotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "documents.jsonl"
        self.write_documents([fixture_document()])

    def tearDown(self):
        self.temporary.cleanup()

    def write_documents(self, docs):
        self.input.write_text("\n".join(json.dumps(doc) for doc in docs), encoding="utf-8")

    def args(self, *more):
        return pilot.parser().parse_args(["--input", str(self.input), "--cache-dir", str(self.directory / "cache"),
                                          "--dimensions", "768", *more])

    def env(self):
        return {"GEMINI_API_KEY": "unit-test-not-real-key", "GEMINI_PROJECT_ID": "unit-test-project",
                "GEMINI_FREE_TIER_CONFIRMED": "true", "GEMINI_EMBEDDING_LIMITS_MODEL": pilot.DEFAULT_MODEL,
                "GEMINI_EMBEDDING_RPM": "15", "GEMINI_EMBEDDING_RPD": "500", "GEMINI_EMBEDDING_TPM": "100000"}

    def response(self):
        return {"embedding": {"values": fixture_vector()}, "usageMetadata": {"promptTokenCount": 100}}

    def test_default_preview_is_offline_even_with_a_key(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        result = pilot.run(self.args(), self.env(), transport)
        self.assertEqual(result["api_calls"], 0)
        self.assertEqual(result["requests_previewed"], 1)
        transport.assert_not_called()
        preview = json.loads((self.directory / "cache/embedding-preview.json").read_text(encoding="utf-8"))
        self.assertIsNone(preview["channel_weights"])
        self.assertNotIn("unit-test-not-real-key", json.dumps(preview))
        self.assertIn(fixture_document()["text"], preview["requests"][0]["body"]["content"]["parts"][0]["text"])
        self.assertFalse((self.directory / "cache/embedding-pilot-results.json").exists())

    def test_current_rest_contract_has_prefix_config_no_tasktype_and_no_truncation(self):
        body = pilot.provider_body("Exact text.")
        self.assertEqual(body["model"], "models/gemini-embedding-2")
        self.assertEqual(body["content"]["parts"], [{"text": "task: clustering | query: Exact text."}])
        self.assertEqual(body["embedContentConfig"], {"outputDimensionality": 3072, "autoTruncate": False})
        self.assertNotIn("taskType", json.dumps(body))
        for dimensions in (768, 1536, 3072):
            self.assertEqual(pilot.provider_body("text", dimensions=dimensions)["embedContentConfig"]["outputDimensionality"], dimensions)
        with self.assertRaises(pilot.PilotError):
            pilot.provider_body("text", dimensions=1)

    def test_embedding_quotas_are_explicit_and_cannot_borrow_text_model_limits(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        text_only = {"GEMINI_API_KEY": "fixture", "GEMINI_PROJECT_ID": "fixture", "GEMINI_FREE_TIER_CONFIRMED": "true",
                     "GEMINI_LIMITS_MODEL": pilot.DEFAULT_MODEL, "GEMINI_PROJECT_RPM": "100", "GEMINI_PROJECT_RPD": "1000", "GEMINI_PROJECT_TPM": "100000"}
        invalid = [{}, text_only, {**self.env(), "GEMINI_EMBEDDING_LIMITS_MODEL": "gemini-3.5-flash-lite"},
                   {**self.env(), "GEMINI_FREE_TIER_CONFIRMED": "false"}, {**self.env(), "GEMINI_API_KEY": ""},
                   {**self.env(), "GEMINI_EMBEDDING_TPM": ""}]
        for env in invalid:
            with self.assertRaises(pilot.PilotError):
                pilot.run(self.args("--execute"), env, transport)
        transport.assert_not_called()
        _, limits = pilot.embedding_execution_config(pilot.DEFAULT_MODEL, {**self.env(), "GEMINI_EMBEDDING_RPD": "10"})
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (6, 10, 10000))

    def test_local_embedding_caps_do_not_borrow_generation_allowances(self):
        environ = {"GEMINI_API_KEY": "unit-test-not-real-key", "GEMINI_FREE_TIER_CONFIRMED": "true",
                   "GEMINI_LIMITS_MODEL": "gemini-3.5-flash-lite", "GEMINI_PROJECT_RPM": "1",
                   "GEMINI_PROJECT_RPD": "1", "GEMINI_PROJECT_TPM": "100"}
        original = dict(environ)
        _, limits = pilot.embedding_execution_config(pilot.DEFAULT_MODEL, environ, 999, 9999, 999999,
                                                    local_pilot=True)
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (2, 32, 50000))
        self.assertEqual(limits.project, "local-pilot-unresolved-project")
        self.assertEqual(environ, original)
        # Its own lower allowance still applies, without substituting the
        # generation model's unrelated or missing quota fields.
        embedding_limits = {**environ, "GEMINI_EMBEDDING_LIMITS_MODEL": pilot.DEFAULT_MODEL,
                            "GEMINI_EMBEDDING_RPM": "1", "GEMINI_EMBEDDING_RPD": "5",
                            "GEMINI_EMBEDDING_TPM": "4000"}
        _, limits = pilot.embedding_execution_config(pilot.DEFAULT_MODEL, embedding_limits, 999, 9999, 999999,
                                                    local_pilot=True)
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (1, 5, 4000))

    def test_local_embedding_still_requires_key_assertion_and_requested_model(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        minimal = {"GEMINI_API_KEY": "fixture", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        for environ in ({}, {**minimal, "GEMINI_API_KEY": ""},
                        {**minimal, "GEMINI_FREE_TIER_CONFIRMED": "false"}):
            with self.subTest(environ_keys=list(environ)):
                with self.assertRaises(pilot.PilotError):
                    pilot.run(self.args("--execute", "--local-pilot-budget"), environ, transport)
        with self.assertRaises(pilot.PilotError):
            pilot.run(self.args("--execute", "--local-pilot-budget", "--model", "unrequested-model"), minimal, transport)
        transport.assert_not_called()

    def test_local_embedding_result_is_honest_about_unverified_provider_limits(self):
        environ = {"GEMINI_API_KEY": "unit-test-not-real-key", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        transport = Mock(return_value=self.response())
        result = pilot.run(self.args("--execute", "--local-pilot-budget", "--rpm", "999",
                                     "--rpd", "9999", "--tpm", "999999"), environ, transport)
        transport.assert_called_once()
        self.assertEqual(result["local_limits"], {"rpm": 2, "rpd": 32, "tpm": 50000})
        self.assertIn("provider quotas unverified", result["quota_basis"])
        self.assertIn("not verified", result["billing_basis"])
        self.assertEqual(result["local_scope"], "local-pilot-unresolved-project")
        ledger = json.loads((self.directory / "cache/text-request-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger[0]["project"], result["local_scope"])
        self.assertEqual(ledger[0]["model"], pilot.DEFAULT_MODEL)
        self.assertNotIn(environ["GEMINI_API_KEY"], json.dumps(result) + json.dumps(ledger))

    def test_normal_embedding_gates_remain_after_local_mode_is_added(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        for missing in ("GEMINI_PROJECT_ID", "GEMINI_EMBEDDING_LIMITS_MODEL", "GEMINI_EMBEDDING_RPM",
                        "GEMINI_EMBEDDING_RPD", "GEMINI_EMBEDDING_TPM"):
            environ = self.env()
            del environ[missing]
            with self.subTest(missing=missing):
                with self.assertRaises(pilot.PilotError):
                    pilot.run(self.args("--execute"), environ, transport)
        transport.assert_not_called()

    def test_local_to_normal_embedding_transition_does_not_reset_daily_allowance(self):
        minimal = {"GEMINI_API_KEY": "unit-test-not-real-key", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        transport = Mock(return_value=self.response())
        first = pilot.run(self.args("--execute", "--local-pilot-budget", "--rpd", "1"), minimal, transport)
        self.assertEqual(first["api_calls_this_run"], 1)
        self.write_documents([fixture_document("new-document")])
        second = pilot.run(self.args("--execute", "--rpd", "1"), self.env(), transport)
        self.assertEqual(second["api_calls_this_run"], 0)
        self.assertIn("daily", second["stop_reason"])
        transport.assert_called_once()

    def test_vector_validation_rejects_wrong_shape_nonfinite_bool_zero_and_truncation(self):
        self.assertAlmostEqual(math.hypot(*pilot.normalize_vector([3.0, 4.0], 2)), 1.0)
        self.assertEqual(pilot.normalize_vector([3.0, 4.0], 2), [0.6, 0.8])
        for values in ([1.0], [True, 0], [1, "2"], [float("inf"), 1], [float("nan"), 1], [10 ** 1000, 1], [0, 0], None):
            with self.assertRaises(pilot.PilotError):
                pilot.normalize_vector(values, 2)
        for response in ({"embeddings": [{"values": [1, 0]}]},
                         {"embedding": {"values": [1, 0], "truncated": True}}):
            with self.assertRaises(pilot.PilotError):
                pilot.validate_response(response, 2)
        vector = pilot.normalize_vector([1e308, 1e308], 2)
        self.assertTrue(all(math.isfinite(x) for x in vector))
        self.assertAlmostEqual(math.hypot(*vector), 1)

    def test_cache_identity_changes_for_content_model_dimensions_or_prefix(self):
        doc = fixture_document()
        base = pilot.request_identity(doc, pilot.DEFAULT_MODEL, 3072)
        variants = [pilot.request_identity({**doc, "text": "Different content"}, pilot.DEFAULT_MODEL, 3072),
                    pilot.request_identity(doc, "next-model", 3072),
                    pilot.request_identity(doc, pilot.DEFAULT_MODEL, 768),
                    pilot.request_identity(doc, pilot.DEFAULT_MODEL, 3072, "different prefix: ")]
        self.assertTrue(all(identity != base for identity in variants))
        self.assertEqual(base, pilot.request_identity({**doc, "country": "ANOTHER"}, pilot.DEFAULT_MODEL, 3072))

    def test_long_document_is_reviewable_but_execution_is_blocked_not_truncated(self):
        self.write_documents([{**fixture_document(), "text": "x" * 8193}])
        transport = Mock(side_effect=AssertionError("network forbidden"))
        result = pilot.run(self.args(), self.env(), transport)
        self.assertEqual(result["blocked_inputs"], 1)
        with self.assertRaises(pilot.PilotError):
            pilot.run(self.args("--execute"), self.env(), transport)
        transport.assert_not_called()
        preview = json.loads((self.directory / "cache/embedding-preview.json").read_text(encoding="utf-8"))
        self.assertEqual(len(preview["requests"][0]["body"]["content"]["parts"][0]["text"]), len(pilot.PREFIX) + 8193)

    def test_successful_checkpoints_resume_without_calls_and_have_separate_artifacts(self):
        transport = Mock(return_value=self.response())
        first = pilot.run(self.args("--execute"), self.env(), transport)
        second = pilot.run(self.args("--execute"), self.env(), transport)
        self.assertEqual(first["api_calls_this_run"], 1)
        self.assertEqual(second["api_calls_this_run"], 0)
        self.assertEqual(transport.call_count, 1)
        result = json.loads((self.directory / "cache/embedding-pilot-results.json").read_text(encoding="utf-8"))
        self.assertEqual(result["observations"]["one"]["vector"][0], 1)
        self.assertIsNone(result["profiles"][0]["combined_vector"])
        ledger = json.loads((self.directory / "cache/text-request-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger[0]["model"], pilot.DEFAULT_MODEL)
        self.assertNotIn("unit-test-not-real-key", json.dumps(result) + json.dumps(ledger))
        self.assertFalse((self.directory / "cache/text-checkpoints.json").exists())

    def test_429_stops_immediately_and_failure_is_not_retried_implicitly(self):
        self.write_documents([fixture_document("one"), fixture_document("two", source="B")])
        transport = Mock(side_effect=pilot.ProviderError(429))
        result = pilot.run(self.args("--execute"), self.env(), transport)
        self.assertEqual(transport.call_count, 1)
        self.assertIn("429", result["stop_reason"])
        self.assertEqual(result["request_statuses"], {"failed": 1, "pending": 1})
        ledger = json.loads((self.directory / "cache/text-request-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger[0]["status"], "failed")

    def test_source_balancing_keeps_four_channels_separate_and_absence_null(self):
        docs, observations = [], {}
        for i in range(9):
            doc = {**fixture_document(str(i), source="A"), "source_group": "a"}
            docs.append(doc); observations[doc["id"]] = {"vector": [1.0, 0.0]}
        doc = {**fixture_document("b", source="B"), "source_group": "b"}
        docs.append(doc); observations["b"] = {"vector": [0.0, 1.0]}
        official = {**fixture_document("official", channel="official"), "source_group": "government"}
        docs.append(official); observations["official"] = {"vector": [0.0, -1.0]}
        result = pilot.aggregate_channels(docs, observations, 2)[0]
        news = result["channels"]["news"]
        self.assertAlmostEqual(news["vector"][0], math.sqrt(0.5))
        self.assertAlmostEqual(news["vector"][1], math.sqrt(0.5))
        self.assertEqual(news["publisher_weights"], {"a": 0.5, "b": 0.5})
        self.assertEqual(result["channels"]["official"]["vector"], [0.0, -1.0])
        self.assertIsNone(result["channels"]["social"])
        self.assertIsNone(result["channels"]["culture"])
        for key in ("channel_weights", "combined_vector", "combined_score", "joint_distance"):
            self.assertIsNone(result[key])

    def test_unassigned_is_never_a_national_profile(self):
        docs = [{**fixture_document(country="UNASSIGNED"), "source_group": "a"}]
        self.assertEqual(pilot.aggregate_channels(docs, {"one": {"vector": [1.0, 0.0]}}, 2), [])

    def test_run_cap_is_enforced_and_values_above_twelve_rejected(self):
        self.write_documents([fixture_document("one"), fixture_document("two", source="B")])
        transport = Mock(return_value=self.response())
        result = pilot.run(self.args("--execute", "--max-requests", "1"), self.env(), transport)
        self.assertEqual(transport.call_count, 1)
        self.assertIn("cap", result["stop_reason"])
        with self.assertRaises(pilot.PilotError):
            pilot.run(self.args("--max-requests", "13"), self.env(), transport)

    def test_uncertain_checkpoint_requires_explicit_retry(self):
        args = self.args("--execute")
        doc = pilot.read_documents(self.input)[0]
        identity = pilot.request_identity(doc, pilot.DEFAULT_MODEL, 768)
        pilot.atomic_json(args.cache_dir / "embedding-checkpoints.json", {identity: {"status": "reserved"}})
        transport = Mock(return_value=self.response())
        result = pilot.run(args, self.env(), transport)
        self.assertEqual(result["api_calls_this_run"], 0)
        transport.assert_not_called()
        result = pilot.run(self.args("--execute", "--retry-failed"), self.env(), transport)
        self.assertEqual(result["api_calls_this_run"], 1)
        history = [json.loads(line) for line in (args.cache_dir / "embedding-checkpoint-history.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["request_identity"], identity)
        self.assertEqual(history[0]["checkpoint"], {"status": "reserved"})

    def test_failed_then_interrupted_retries_preserve_flat_append_only_history(self):
        args = self.args("--execute")
        checkpoint_path = args.cache_dir / "embedding-checkpoints.json"
        history_path = args.cache_dir / "embedding-checkpoint-history.jsonl"
        pilot.run(args, self.env(), Mock(side_effect=pilot.ProviderError(503)))
        original = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        identity = next(iter(original))
        original[identity]["review_audit"] = {"note": "Preserve prior failure metadata."}
        pilot.atomic_json(checkpoint_path, original)

        def crash_after_archive(*_):
            history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(history[0]["checkpoint"], original[identity])
            active = json.loads(checkpoint_path.read_text(encoding="utf-8"))[identity]
            self.assertEqual(active["status"], "reserved")
            raise KeyboardInterrupt("synthetic interruption after reservation")

        with self.assertRaises(KeyboardInterrupt):
            pilot.run(self.args("--execute", "--retry-failed"), self.env(), Mock(side_effect=crash_after_archive))
        interrupted = json.loads(checkpoint_path.read_text(encoding="utf-8"))[identity]
        first_bytes = history_path.read_bytes()
        transport = Mock(return_value=self.response())
        result = pilot.run(self.args("--execute", "--retry-failed"), self.env(), transport)
        self.assertEqual(result["api_calls_this_run"], 1)
        self.assertTrue(history_path.read_bytes().startswith(first_bytes))
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([entry["checkpoint"] for entry in history], [original[identity], interrupted])
        self.assertEqual([entry["checkpoint"]["status"] for entry in history], ["failed", "reserved"])
        self.assertTrue(all(entry["request_identity"] == identity for entry in history))
        self.assertTrue(all("history" not in entry["checkpoint"] for entry in history))
        current = json.loads(checkpoint_path.read_text(encoding="utf-8"))[identity]
        self.assertEqual(current["status"], "success")
        self.assertNotIn("history", current)
        self.assertFalse((args.cache_dir / "text-checkpoint-history.jsonl").exists())

    def test_retry_archive_failure_prevents_embedding_transport_and_replacement(self):
        args = self.args("--execute", "--retry-failed")
        doc = pilot.read_documents(self.input)[0]
        identity = pilot.request_identity(doc, pilot.DEFAULT_MODEL, 768)
        original = {identity: {"status": "failed", "error": "Original failure"}}
        checkpoint_path = args.cache_dir / "embedding-checkpoints.json"
        pilot.atomic_json(checkpoint_path, original)
        transport = Mock(side_effect=AssertionError("network forbidden"))
        with patch.object(pilot, "archive_checkpoint", side_effect=OSError("synthetic write failure")):
            with self.assertRaises(OSError):
                pilot.run(args, self.env(), transport)
        self.assertEqual(json.loads(checkpoint_path.read_text(encoding="utf-8")), original)
        transport.assert_not_called()

    def test_invalid_cached_vector_is_rejected_before_new_calls(self):
        args = self.args("--execute")
        doc = pilot.read_documents(self.input)[0]
        identity = pilot.request_identity(doc, pilot.DEFAULT_MODEL, 768)
        pilot.atomic_json(args.cache_dir / "embedding-checkpoints.json", {identity: {"status": "success", "vector": [1]}})
        transport = Mock(side_effect=AssertionError("network forbidden"))
        with self.assertRaises(pilot.PilotError):
            pilot.run(args, self.env(), transport)
        transport.assert_not_called()

    def test_provider_uses_fixed_https_header_and_refuses_redirects(self):
        with patch.object(pilot.urllib.request, "build_opener") as factory:
            opened = factory.return_value.open.return_value.__enter__.return_value
            opened.read.return_value = json.dumps(self.response())
            pilot.request_provider(pilot.DEFAULT_MODEL, "unit-test-not-real-key", pilot.provider_body("fixture", dimensions=768))
            factory.assert_called_once_with(pilot.NoRedirect)
            request = factory.return_value.open.call_args.args[0]
            self.assertEqual(request.full_url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent")
            self.assertNotIn("unit-test-not-real-key", request.full_url)
            self.assertEqual(request.get_header("X-goog-api-key"), "unit-test-not-real-key")


if __name__ == "__main__":
    unittest.main()
