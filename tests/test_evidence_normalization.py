"""Only exact document substrings may survive evidence wrapper normalization."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from text_pilot import PilotError, validate_response


class EvidenceNormalizationTests(unittest.TestCase):
    def response(self, quote):
        return json.dumps({'document_perspective': 'Synthetic test narrator.', 'concepts': {
            'trust': {'score': 0.5, 'evidence': [quote], 'reason': 'Test fixture.', 'model_self_assessment': 'medium'}}})

    def test_decorative_pair_requires_verbatim_interior_and_records_audit(self):
        text = 'People trust their neighbors.'
        for quote in ['“' + text + '”', '"' + text + '"', '‘' + text + '’']:
            audit = []
            result = validate_response(self.response(quote), text, [{'id': 'trust'}], audit)
            self.assertEqual(result['concepts']['trust']['evidence'], [text])
            self.assertEqual(audit[0]['returned'], quote)
            self.assertEqual(audit[0]['verbatim'], text)

    def test_changed_content_is_not_repaired(self):
        for quote in ['“People distrust their neighbors.”', '“People trust  their neighbors.”', '“People trust their neighbors!”']:
            with self.assertRaises(PilotError):
                validate_response(self.response(quote), 'People trust their neighbors.', [{'id': 'trust'}], [])

    def test_literal_quotation_marks_in_source_are_preserved(self):
        text = 'The speaker said “People trust their neighbors.”'
        quote = '“People trust their neighbors.”'
        audit = []
        result = validate_response(self.response(quote), text, [{'id': 'trust'}], audit)
        self.assertEqual(result['concepts']['trust']['evidence'], [quote])
        self.assertEqual(audit, [])
