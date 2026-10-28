"""Private review rendering tests with synthetic source/measurement fixtures."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_pilot_review", ROOT / "scripts/build_pilot_review.py")
review = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = review
SPEC.loader.exec_module(review)


def fixture():
    text = '<script>alert("fixture")</script> This fixture is not scientific evidence.'
    return {"id": "fixture", "label": "Synthetic review fixture", "scope": "TEST ONLY",
            "documents": [{"id": "accepted", "text": text, "source": '<img src=x onerror="bad">',
                           "country": "UNASSIGNED", "channel": "news", "url": "javascript:alert(1)", "published_at": "2025-01-01T00:00:00Z"},
                          {"id": "rejected", "text": "A rejected fixture document.", "source": "Fixture publisher",
                           "country": "UNASSIGNED", "channel": "news", "url": "https://example.org/source"}],
            "config": {"id": "fixture", "version": "1.0.0", "concepts": [{"id": "zero", "label": "Zero fixture"}, {"id": "unknown", "label": "Unknown fixture"}]},
            "result": {"config_id": "fixture", "config_version": "1.0.0", "observations": {"accepted": {"concepts": {
                "zero": {"score": 0, "reason": "<b>Untrusted reason</b>", "evidence": [text], "model_self_assessment": "low"},
                "unknown": {"score": None, "reason": "No evidence", "evidence": [], "model_self_assessment": "insufficient"}}}},
                "request_statuses": {"success": 1, "failed": 1}, "selection": {}}}


class PrivateReviewTests(unittest.TestCase):
    def test_all_document_model_and_audit_content_is_escaped_without_network_assets(self):
        flag = {"flags": [{"document_id": "accepted", "concept_id": "zero", "reason": "<script>flag</script>"}]}
        page, counts = review.build_page([fixture()], flag)
        self.assertNotIn('<script>', page)
        self.assertNotIn('<img ', page)
        self.assertNotIn('href="javascript:', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertIn('&lt;b&gt;Untrusted reason&lt;/b&gt;', page)
        self.assertIn("default-src 'none'", page)
        self.assertNotIn('<link ', page)
        self.assertIn('rel="noopener noreferrer"', page)
        self.assertIn('href="https://example.org/source"', page)
        self.assertIn('Audit flag · human review pending', page)
        self.assertEqual(counts[0]["accepted_documents"], 1)

    def test_zero_null_and_failed_output_remain_distinct_and_source_is_reviewable(self):
        page, counts = review.build_page([fixture()])
        self.assertIn('<strong>0</strong>', page)
        self.assertIn('Null · insufficient evidence', page)
        self.assertIn('No accepted output · run has failed requests', page)
        self.assertIn('not a set of null concept scores', page)
        self.assertIn('Read the supplied source text', page)
        self.assertIn('Exact substring found in supplied text', page)
        self.assertEqual(counts[0], {"documents": 2, "accepted_documents": 1, "complete_documents": 1})

    def test_private_output_boundary_and_url_credentials_are_rejected(self):
        self.assertEqual(review.validate_output_path(ROOT / '.cache/pilot-review.html'), (ROOT / '.cache/pilot-review.html').resolve())
        for path in (ROOT / 'public/pilot-review.html', ROOT / '.cache/../public/pilot-review.html', ROOT / '.cache/pilot-review.json'):
            with self.assertRaises(review.ReviewError):
                review.validate_output_path(path)
        for url in ('data:text/html,bad', 'javascript:bad', 'https://user:password@example.org/', 'https://example.org/?api_key=fixture-secret'):
            self.assertIsNone(review.safe_url(url))
        self.assertEqual(review.safe_url('https://example.org/news?id=1'), 'https://example.org/news?id=1')

    def test_revised_codebook_cannot_be_displayed_as_original_measurement_rules(self):
        for field, value in (("version", "1.1.0"), ("id", "different-codebook")):
            corpus = fixture()
            corpus["config"][field] = value
            with self.assertRaisesRegex(review.ReviewError, "must match"):
                review.build_page([corpus])


if __name__ == '__main__':
    unittest.main()
