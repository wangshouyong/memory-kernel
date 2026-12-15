# SPDX-License-Identifier: Apache-2.0
"""End-to-end checks for the self-hosted memory example, using only loopback."""
from __future__ import annotations

import json
from pathlib import Path
import runpy
import secrets
import tempfile
import unittest

# Load the sibling example even when another installed package is named examples.
example = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples' / 'quickstart.py'))

from memory_kernel import AnchorLedger, Citation, Claim, enforce
from memory_kernel.ledger import ChainBroken
from planz_api import MEMORY_ANSWER_PATH, MEMORY_SEARCH_PATH


class MemoryRoundTripTests(unittest.TestCase):
    def test_http_bm25_recall_verify_and_reopen(self):
        result = example['run']()
        self.assertEqual(result['bm25_first'], 'What was the color we agreed on?')
        self.assertEqual(result['recall'], {
            'queries': 1, 'model_queries': 0, 'failed': 0, 'rewrite': 'skipped',
        })
        self.assertEqual(result['quote'], 'Release date is Monday.')
        self.assertEqual(result['citation'], 'citations_verified')
        self.assertEqual(result['forged_citation'], 'quote_not_verbatim')
        self.assertEqual(result['enforce'], 'verified')
        self.assertEqual(result['forged_enforce'], 'rejected')
        self.assertEqual(result['reopened_records'], 3)
        self.assertIs(result['chain_verified'], True)

    def test_api_checks_token_and_anchor_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            key = secrets.token_bytes(32)
            path = Path(folder) / 'ledger.jsonl'
            ledger = AnchorLedger(path, key)
            first, second = [ledger.append(text, source_id='sample', episode_id='one',
                                          turn_index=i, speaker='user')
                             for i, text in enumerate(['Build passed.', 'Code reviewed.'])]
            with example['local_api'](path, key) as (port, token):
                with self.assertRaisesRegex(RuntimeError, 'HTTP 401'):
                    example['post'](port, '', MEMORY_SEARCH_PATH, {'query': 'Build'})
                response = example['post'](port, token, MEMORY_ANSWER_PATH, {
                    'text': first.content,
                    'cites': [{'anchor': second.id, 'quote': first.content}],
                })
                self.assertEqual(response['state'], 'citations_unverifiable')
                self.assertEqual(response['citations'][0]['reason'], 'quote_not_verbatim')
                self.assertEqual(response['valid'], 0)
                self.assertEqual(response['invalid'], 1)

    def test_full_enforcement_checks_offset_and_allowed_span(self):
        ledger = AnchorLedger(None, secrets.token_bytes(32))
        rec = ledger.append('Build passed.', source_id='sample', episode_id='one',
                            turn_index=0, speaker='user', char_span=(0, 12))
        exact = enforce(ledger, Claim(Citation(rec.id, 0, 'Build passed')))
        self.assertEqual(exact.verdict, 'verified')
        for offset, quote in [(1, 'Build'), (0, 'Build passed.'), (0, 'Build failed')]:
            with self.subTest(offset=offset, quote=quote):
                rejected = enforce(ledger, Claim(Citation(rec.id, offset, quote)))
                self.assertEqual(rejected.verdict, 'rejected')
                self.assertEqual(rejected.rejected_cause, 'verbatim')

    def test_reopen_rejects_edited_record_and_wrong_key(self):
        with tempfile.TemporaryDirectory() as folder:
            key = secrets.token_bytes(32)
            path = Path(folder) / 'ledger.jsonl'
            ledger = AnchorLedger(path, key)
            ledger.append('Build passed.', source_id='sample', episode_id='one', turn_index=0)
            self.assertEqual(AnchorLedger(path, key).verify_chain(), (True, None))
            with self.assertRaises(ChainBroken):
                AnchorLedger(path, secrets.token_bytes(32))
            edited = json.loads(path.read_text(encoding='utf-8'))
            edited['content'] = 'Build failed.'
            altered_path = Path(folder) / 'altered.jsonl'
            altered_path.write_text(json.dumps(edited) + '\n', encoding='utf-8')
            with self.assertRaises(ChainBroken):
                AnchorLedger(altered_path, key)


if __name__ == '__main__':
    unittest.main()
