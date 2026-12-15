# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests for standalone supplemental recall."""
from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

from planz_recall import (
    MAX_CANDIDATES, RewriteUnavailable, SearchUnavailable, is_recall_query,
    lexical_candidates, supplement_recall,
)


QUESTION = 'What was the release date we agreed on?'


def row(anchor, content='draft', *, source='public'):
    return {'anchor': anchor, 'content': content, 'speaker': 'user', 'source_id': source}


def scoped(rows):
    return [item for item in rows if item.get('source_id') == 'public']


class StandaloneRecallTests(unittest.TestCase):
    def test_local_subject_and_query_bounds(self):
        self.assertEqual(lexical_candidates(QUESTION), ['release date'])
        self.assertEqual(lexical_candidates('上次定的上线时间是什么？'), ['上线时间'])
        self.assertFalse(is_recall_query('Explain this algorithm.'))
        self.assertFalse(is_recall_query(QUESTION + 'x' * 181))

    def test_all_early_returns_respect_scope(self):
        blocked = row('blocked', 'release date', source='other')
        good = row('ok', 'release date is pending')
        for question, original, expected in [
            ('Count items.', [blocked], []), (QUESTION, [blocked, good], [good]),
        ]:
            with self.subTest(question=question):
                rows, stats = supplement_recall(
                    question, original, search=self.fail, clean=scoped, complete=self.fail,
                )
                self.assertEqual((rows, stats), (expected, {}))
        rows, stats = supplement_recall(QUESTION, [blocked], search=lambda _: [blocked], clean=scoped)
        self.assertEqual(rows, [])
        self.assertEqual(stats, {'queries': 1, 'model_queries': 0, 'failed': 0, 'rewrite': 'unconfigured'})

    def test_original_priority_and_duplicate_anchors(self):
        first = row('first')
        other = row('next')
        extra = row('extra', 'release date is pending')
        blocked = row('blocked', source='other')
        original = [blocked, first, other]
        rows, stats = supplement_recall(
            QUESTION, original, clean=scoped, complete=self.fail,
            search=lambda _: [blocked, extra, extra, row('next', 'another payload')],
        )
        self.assertEqual(rows, [first, other, extra])
        self.assertIs(rows[1], other)
        self.assertEqual(original, [blocked, first, other])
        self.assertEqual(stats['rewrite'], 'skipped')

    def test_model_context_and_query_budget(self):
        question = '还记得上次那个端口是多少吗？'
        history = [{'role': 'user', 'content': 'older'}, {'role': 'user', 'content': 'x' * 200},
                   {'role': 'user', 'content': 'hidden', 'hidden': True},
                   {'role': 'assistant', 'content': 'assistant'}, {'role': 'user', 'content': 'gateway'},
                   {'role': 'user', 'content': question}]
        complete = Mock(return_value='["端口", "gateway", "GATEWAY", "proxy", "listener", "extra"]')
        lookup = Mock(return_value=[])
        _, stats = supplement_recall(question, [], search=lookup, recent_messages=history, complete=complete)
        messages = complete.call_args.args[0]
        self.assertEqual(json.loads(messages[1]['content']), {
            'question': question, 'recent_user_messages': ['x' * 160, 'gateway'],
        })
        self.assertEqual({call.args[0] for call in lookup.call_args_list}, {'端口', 'gateway', 'proxy', 'listener'})
        self.assertEqual(lookup.call_count, MAX_CANDIDATES)
        self.assertEqual(stats, {'queries': 4, 'model_queries': 3, 'failed': 0, 'rewrite': 'ok'})

    def test_no_reference_never_sends_history(self):
        complete = Mock(return_value='["schedule"]')
        result = row('result', 'schedule')
        rows, _ = supplement_recall(
            QUESTION, [], search=lambda phrase: [result] if phrase == 'schedule' else [],
            complete=complete, recent_messages=[{'role': 'user', 'content': 'unrelated'}],
        )
        self.assertEqual(rows, [result])
        self.assertEqual(json.loads(complete.call_args.args[0][1]['content'])['recent_user_messages'], [])

    def test_recoverable_errors_preserve_original(self):
        for complete, expected in [
            (Mock(side_effect=RewriteUnavailable()), 'unavailable'),
            (Mock(return_value='malformed'), 'invalid_response'),
            (Mock(return_value='{}'), 'invalid_response'),
        ]:
            with self.subTest(expected=expected):
                original = [row('original')]
                rows, stats = supplement_recall(
                    QUESTION, original, search=Mock(side_effect=SearchUnavailable()), complete=complete,
                )
                self.assertEqual(rows, original)
                self.assertEqual(stats, {'queries': 1, 'model_queries': 0, 'failed': 1, 'rewrite': expected})
        with self.assertRaisesRegex(RuntimeError, 'unexpected'):
            supplement_recall(QUESTION, [], search=Mock(side_effect=RuntimeError('unexpected')))

    def test_late_search_is_excluded_and_counted(self):
        with patch('planz_recall.wait', side_effect=lambda futures, timeout: (set(), set(futures))) as wait:
            rows, stats = supplement_recall(QUESTION, [], search=lambda _: [row('late')])
        self.assertEqual(wait.call_args.kwargs, {'timeout': 2})
        self.assertEqual(rows, [])
        self.assertEqual(stats['failed'], 1)


if __name__ == '__main__':
    unittest.main()
