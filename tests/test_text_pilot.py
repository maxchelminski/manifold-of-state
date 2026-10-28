"""Offline contract tests. All model outputs here are synthetic test fixtures."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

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

    def test_local_pilot_caps_unverified_configuration_without_inventing_quotas(self):
        environ = {"GEMINI_API_KEY": "unit-test-only-key", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        original = dict(environ)
        _, limits = pilot.execution_config(pilot.DEFAULT_MODEL, environ, rpm=999, rpd=9999, tpm=999999,
                                          local_pilot=True)
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (2, 32, 50000))
        self.assertEqual(limits.project, "local-pilot-unresolved-project")
        self.assertEqual(environ, original)
        # The fallback scope remains stable across restarts/key rotation; it is
        # deliberately not presented as a discovered provider project ID.
        _, resumed = pilot.execution_config(pilot.DEFAULT_MODEL, {**environ, "GEMINI_API_KEY": "another-fixture"},
                                            local_pilot=True)
        self.assertEqual(resumed.project, limits.project)
        _, named = pilot.execution_config(pilot.DEFAULT_MODEL, {**environ, "GEMINI_PROJECT_ID": "known-project"},
                                          local_pilot=True)
        self.assertEqual(named.project, "known-project")

    def test_local_mode_still_requires_key_free_assertion_and_prepared_model(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        minimal = {"GEMINI_API_KEY": "fixture", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        for environ in ({}, {**minimal, "GEMINI_API_KEY": ""},
                        {**minimal, "GEMINI_FREE_TIER_CONFIRMED": "false"}):
            with self.subTest(environ_keys=list(environ)):
                with self.assertRaises(pilot.PilotError):
                    pilot.run(self.args("--execute", "--local-pilot-budget"), environ, transport)
        for model in ("unrequested-model", "../invalid-model"):
            with self.subTest(model=model):
                with self.assertRaises(pilot.PilotError):
                    pilot.run(self.args("--execute", "--local-pilot-budget", "--model", model), minimal, transport)
        transport.assert_not_called()

    def test_normal_mode_does_not_inherit_local_mode_exceptions(self):
        transport = Mock(side_effect=AssertionError("network forbidden"))
        for missing in ("GEMINI_PROJECT_ID", "GEMINI_LIMITS_MODEL", "GEMINI_PROJECT_RPM",
                        "GEMINI_PROJECT_RPD", "GEMINI_PROJECT_TPM"):
            environ = self.env()
            del environ[missing]
            with self.subTest(missing=missing):
                with self.assertRaises(pilot.PilotError):
                    pilot.run(self.args("--execute"), environ, transport)
        transport.assert_not_called()

    def test_local_mode_honors_lower_same_model_allowances_only(self):
        environ = {**self.env(), "GEMINI_PROJECT_RPM": "1", "GEMINI_PROJECT_RPD": "7",
                   "GEMINI_PROJECT_TPM": "4000"}
        _, limits = pilot.execution_config(pilot.DEFAULT_MODEL, environ, 999, 9999, 999999, local_pilot=True)
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (1, 7, 4000))
        _, limits = pilot.execution_config(pilot.DEFAULT_MODEL, {**environ, "GEMINI_LIMITS_MODEL": "another-model"},
                                          999, 9999, 999999, local_pilot=True)
        self.assertEqual((limits.rpm, limits.rpd, limits.tpm), (2, 32, 50000))
        for invalid in ("0", "-1", "not-a-limit"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(pilot.PilotError):
                    pilot.execution_config(pilot.DEFAULT_MODEL, {**environ, "GEMINI_PROJECT_RPD": invalid},
                                           local_pilot=True)

    def test_local_result_labels_caps_and_billing_as_unverified(self):
        config = {**self.config, "concepts": self.concepts}
        config_path = self.directory / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        transport = Mock(return_value={"candidates": [{"finishReason": "STOP", "content": {
            "parts": [{"text": json.dumps(fixture_response(self.concepts))}]}}]})
        environ = {"GEMINI_API_KEY": "unit-test-only-key", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        result = pilot.run(self.args("--execute", "--local-pilot-budget", "--config", str(config_path),
                                     "--rpm", "999", "--rpd", "9999", "--tpm", "999999"), environ, transport)
        self.assertEqual(result["api_calls_this_run"], 1)
        self.assertEqual(result["local_limits"], {"rpm": 2, "rpd": 32, "tpm": 50000})
        self.assertIn("provider quotas unverified", result["quota_basis"])
        self.assertIn("not verified", result["billing_basis"])
        self.assertEqual(result["local_scope"], "local-pilot-unresolved-project")
        ledger = json.loads((self.directory / "cache/text-request-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger[0]["project"], result["local_scope"])
        self.assertNotIn(environ["GEMINI_API_KEY"], json.dumps(result) + json.dumps(ledger))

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

    def test_resolving_project_preserves_daily_budget_in_local_and_normal_modes(self):
        minimal = {"GEMINI_API_KEY": "fixture", "GEMINI_FREE_TIER_CONFIRMED": "true"}
        _, unresolved = pilot.execution_config(pilot.DEFAULT_MODEL, minimal, rpd=1, local_pilot=True)
        for local_mode in (False, True):
            with self.subTest(local_mode=local_mode):
                _, resolved = pilot.execution_config(pilot.DEFAULT_MODEL, self.env(), rpd=1, local_pilot=local_mode)
                path = self.directory / f"transition-{local_mode}.json"
                pilot.RequestLedger(path, unresolved, now=lambda: 1700000000).reserve("before-project-id", 100)
                ledger = pilot.RequestLedger(path, resolved, now=lambda: 1700000000)
                with self.assertRaises(pilot.QuotaStop):
                    ledger.reserve("after-project-id", 100)
                self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))), 1)

    def test_unresolved_mode_counts_known_projects_but_keeps_models_separate(self):
        path = self.directory / "reverse-transition.json"
        known = pilot.Limits("known-project", "model-a", 2, 1, 1000)
        pilot.RequestLedger(path, known, now=lambda: 1700000000).reserve("known", 100)
        unresolved = pilot.Limits(pilot.UNRESOLVED_PROJECT, "model-a", 2, 1, 1000)
        with self.assertRaises(pilot.QuotaStop):
            pilot.RequestLedger(path, unresolved, now=lambda: 1700000000).reserve("unknown", 100)
        other_model = pilot.Limits(pilot.UNRESOLVED_PROJECT, "model-b", 2, 1, 1000)
        pilot.RequestLedger(path, other_model, now=lambda: 1700000000).reserve("other-model", 100)
        self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))), 2)

    def test_resolving_project_preserves_minute_request_and_token_budgets(self):
        for rpm, tokens in ((1, 100), (10, 600)):
            with self.subTest(rpm=rpm, tokens=tokens):
                current, waits = [1700000000.0], []
                def sleep(seconds):
                    waits.append(seconds)
                    current[0] += seconds
                path = self.directory / f"minute-transition-{rpm}.json"
                unknown = pilot.Limits(pilot.UNRESOLVED_PROJECT, "model", rpm, 10, 1000)
                known = pilot.Limits("known-project", "model", rpm, 10, 1000)
                pilot.RequestLedger(path, unknown, now=lambda: current[0], sleep=sleep).reserve("first", tokens)
                pilot.RequestLedger(path, known, now=lambda: current[0], sleep=sleep).reserve("second", tokens)
                self.assertGreaterEqual(sum(waits), 60)
                self.assertTrue(all(wait <= 59 for wait in waits))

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

    def test_crash_after_reservation_is_not_retried_without_explicit_opt_in(self):
        config = {**self.config, "concepts": self.concepts}
        config_path = self.directory / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        options = ("--execute", "--config", str(config_path), "--tpm", "50000")
        args = self.args(*options)

        def crash_after_inspecting_reservation(*_):
            checkpoints = json.loads((args.cache_dir / "text-checkpoints.json").read_text(encoding="utf-8"))
            ledger = json.loads((args.cache_dir / "text-request-ledger.json").read_text(encoding="utf-8"))
            self.assertEqual([item["status"] for item in checkpoints.values()], ["reserved"])
            self.assertEqual([item["status"] for item in ledger], ["reserved"])
            raise KeyboardInterrupt("synthetic interruption after reservation")

        with self.assertRaises(KeyboardInterrupt):
            pilot.run(args, self.env(), Mock(side_effect=crash_after_inspecting_reservation))
        original = json.loads((args.cache_dir / "text-checkpoints.json").read_text(encoding="utf-8"))
        transport = Mock(return_value={"candidates": [{"finishReason": "STOP", "content": {
            "parts": [{"text": json.dumps(fixture_response(self.concepts))}]}}]})
        resumed = pilot.run(args, self.env(), transport)
        self.assertEqual(resumed["api_calls_this_run"], 0)
        self.assertEqual(resumed["request_statuses"], {"reserved": 1})
        transport.assert_not_called()
        retried = pilot.run(self.args(*options, "--retry-failed"), self.env(), transport)
        self.assertEqual(retried["api_calls_this_run"], 1)
        ledger = json.loads((args.cache_dir / "text-request-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual([item["status"] for item in ledger], ["reserved", "success"])
        history = [json.loads(line) for line in (args.cache_dir / "text-checkpoint-history.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["checkpoint"], next(iter(original.values())))
        self.assertEqual(history[0]["request_identity"], next(iter(original)))

    def test_two_retries_archive_full_failures_without_nesting_or_rewriting_history(self):
        config_path = self.directory / "small-config.json"
        config_path.write_text(json.dumps({**self.config, "concepts": self.concepts}), encoding="utf-8")
        options = ("--execute", "--config", str(config_path), "--tpm", "50000")
        args = self.args(*options)
        checkpoint_path = args.cache_dir / "text-checkpoints.json"
        history_path = args.cache_dir / "text-checkpoint-history.jsonl"
        outputs = []
        for quote in ("First invented quote.", "Second invented quote."):
            result = fixture_response(self.concepts)
            result["concepts"][self.concepts[0]["id"]]["evidence"] = [quote]
            outputs.append(json.dumps(result))
        outputs.append(json.dumps(fixture_response(self.concepts)))
        calls = []
        def transport(*_):
            index = len(calls)
            if index:
                archived = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(archived), index)  # Archived before transport.
            calls.append(index)
            return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": outputs[index]}]}}]}

        pilot.run(args, self.env(), transport)
        original = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        identity = next(iter(original))
        original[identity]["review_audit"] = {"note": "Preserve all existing checkpoint fields."}
        pilot.atomic_json(checkpoint_path, original)
        pilot.run(self.args(*options, "--retry-failed"), self.env(), transport)
        first_bytes = history_path.read_bytes()
        second = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        pilot.run(self.args(*options, "--retry-failed"), self.env(), transport)
        self.assertTrue(history_path.read_bytes().startswith(first_bytes))
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([entry["checkpoint"] for entry in history], [original[identity], second[identity]])
        self.assertEqual([entry["checkpoint"]["raw_output"] for entry in history], outputs[:2])
        self.assertTrue(all(entry["request_identity"] == identity for entry in history))
        current = json.loads(checkpoint_path.read_text(encoding="utf-8"))[identity]
        self.assertEqual(current["status"], "success")
        self.assertNotIn("history", current)
        self.assertTrue(all("history" not in entry["checkpoint"] for entry in history))

    def test_unwritable_or_incomplete_retry_history_blocks_transport_and_replacement(self):
        config_path = self.directory / "small-config.json"
        config = {**self.config, "concepts": self.concepts}
        config_path.write_text(json.dumps(config), encoding="utf-8")
        args = self.args("--execute", "--retry-failed", "--config", str(config_path), "--tpm", "50000")
        doc = pilot.read_documents(self.input)[0]
        identity = pilot.request_identity(doc, config, self.concepts, args.model, args.max_output_tokens)
        original = {identity: {"status": "failed", "error": "Original failure", "raw_output": "Original raw output"}}
        checkpoint_path = args.cache_dir / "text-checkpoints.json"
        pilot.atomic_json(checkpoint_path, original)
        transport = Mock(side_effect=AssertionError("network forbidden"))
        with patch.object(pilot, "archive_checkpoint", side_effect=OSError("synthetic write failure")):
            with self.assertRaises(OSError):
                pilot.run(args, self.env(), transport)
        self.assertEqual(json.loads(checkpoint_path.read_text(encoding="utf-8")), original)
        history_path = args.cache_dir / "text-checkpoint-history.jsonl"
        fragment = b'{"incomplete":'
        history_path.write_bytes(fragment)
        with self.assertRaisesRegex(pilot.PilotError, "Incomplete checkpoint history"):
            pilot.run(args, self.env(), transport)
        self.assertEqual(history_path.read_bytes(), fragment)
        self.assertEqual(json.loads(checkpoint_path.read_text(encoding="utf-8")), original)
        transport.assert_not_called()

    def test_validation_failure_stops_before_later_requests(self):
        invalid = fixture_response(self.concepts)
        invalid["concepts"][self.concepts[0]["id"]]["evidence"] = ["Invented evidence not in the source."]
        transport = Mock(return_value={"candidates": [{"finishReason": "STOP", "content": {
            "parts": [{"text": json.dumps(invalid)}]}}]})
        result = pilot.run(self.args("--execute", "--tpm", "50000"), self.env(), transport)
        transport.assert_called_once()
        self.assertIn("Evidence", result["stop_reason"])
        self.assertEqual(result["request_statuses"]["failed"], 1)
        self.assertGreater(result["request_statuses"]["pending"], 0)
        ledger = json.loads((self.directory / "cache/text-request-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]["status"], "failed")

    def test_transport_timeout_stops_before_later_requests(self):
        transport = Mock(side_effect=TimeoutError("synthetic timeout"))
        result = pilot.run(self.args("--execute", "--tpm", "50000"), self.env(), transport)
        transport.assert_called_once()
        self.assertIsNotNone(result["stop_reason"])
        self.assertEqual(result["request_statuses"]["failed"], 1)
        self.assertGreater(result["request_statuses"]["pending"], 0)

    def test_invalid_later_cached_success_blocks_all_new_requests(self):
        args = self.args("--execute", "--tpm", "50000")
        doc = pilot.read_documents(self.input)[0]
        last_offset = ((len(self.config["concepts"]) - 1) // args.batch_size) * args.batch_size
        last_concepts = self.config["concepts"][last_offset:]
        identity = pilot.request_identity(doc, self.config, last_concepts, args.model, args.max_output_tokens)
        invalid = fixture_response(last_concepts)
        invalid["concepts"][last_concepts[0]["id"]]["evidence"] = ["This was never in the supplied text."]
        pilot.atomic_json(args.cache_dir / "text-checkpoints.json", {identity: {"status": "success", "result": invalid}})
        transport = Mock(side_effect=AssertionError("network forbidden"))
        with self.assertRaises(pilot.PilotError):
            pilot.run(args, self.env(), transport)
        transport.assert_not_called()
        self.assertFalse((args.cache_dir / "text-request-ledger.json").exists())

    def test_env_loader_does_not_override_or_execute(self):
        path = self.directory / ".env"
        path.write_text("GEMINI_API_KEY='new-key'\nTEXT=$(not-a-command)\n", encoding="utf-8")
        environ = {"GEMINI_API_KEY": "existing-key"}
        pilot.load_env(path, environ)
        self.assertEqual(environ["GEMINI_API_KEY"], "existing-key")
        self.assertEqual(environ["TEXT"], "$(not-a-command)")


if __name__ == "__main__":
    unittest.main()
