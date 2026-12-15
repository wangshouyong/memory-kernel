# SPDX-License-Identifier: Apache-2.0
"""Run a signed memory round trip over loopback with NumPy and no model.

Run ``python examples/quickstart.py`` from an unpacked distribution. All
records, keys and service state are temporary. No external endpoint is used.
"""
from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
import sys
import tempfile
import threading

# Support both the unpacked distribution and the source checkout.
_root = Path(__file__).resolve().parents[1]
if not (_root / 'memory_kernel').is_dir():
    _root = _root.parent
if (_root / 'memory_kernel').is_dir():
    sys.path.insert(0, str(_root))

from memory_kernel import AnchorLedger, Citation, Claim, enforce
from planz_api import MEMORY_ANSWER_PATH, MEMORY_SEARCH_PATH, create_server
from planz_api.__main__ import build_service
from planz_recall import supplement_recall


@contextmanager
def local_api(path: Path, key: bytes):
    """Run the real API with a fresh token, ephemeral port and explicit BM25."""
    token = secrets.token_hex(32)
    service = build_service({
        'PLANZ_LEDGER_KEY': key.hex(),
        'PLANZ_API_LEDGER_PATH': str(path),
        'PLANZ_API_STATE_DIR': str(path.parent / 'state'),
        'PLANZ_API_SEARCHER': 'bm25',
        'PLANZ_API_TOKEN': token,
    })
    with create_server(service.config, service=service, host='127.0.0.1', port=0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02})
        thread.start()
        try:
            yield server.server_port, token
        finally:
            server.shutdown()
            thread.join()


def post(port: int, token: str, route: str, payload: dict) -> dict:
    connection = HTTPConnection('127.0.0.1', port, timeout=5)
    try:
        connection.request('POST', route, json.dumps(payload).encode('utf-8'), {
            'Content-Type': 'application/json', 'Authorization': f'Bearer {token}',
        })
        with connection.getresponse() as response:
            body = json.load(response)
            if response.status != 200:
                raise RuntimeError(f'{route} returned HTTP {response.status}')
            return body
    finally:
        connection.close()


def run() -> dict:
    question = 'What was the release date we agreed on?'
    key = secrets.token_bytes(32)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'ledger.jsonl'
        ledger = AnchorLedger(path, key)
        # The distractor shares more words with the question than the real note.
        notes = ['What was the color we agreed on?', 'Release date is Monday.', 'Build passed.']
        records = [ledger.append(text, source_id='example', episode_id='release',
                                 turn_index=i, speaker='user') for i, text in enumerate(notes)]
        with local_api(path, key) as (port, token):
            def search(phrase: str) -> list:
                result = post(port, token, MEMORY_SEARCH_PATH, {'query': phrase, 'top_k': 1})
                if 'BM25' not in result['note']:
                    raise RuntimeError('Expected the BM25 searcher')
                return result['results']

            initial = search(question)
            rows, stats = supplement_recall(question, initial, search=search)
            if (not initial or initial[0]['anchor'] != records[0].id or
                    stats.get('queries') != 1 or stats['failed'] or stats['model_queries']):
                raise RuntimeError('Expected one supplemental lexical query')
            # Show the additional result rather than treating the first hit as an answer.
            original_ids = {row['anchor'] for row in initial}
            added = [row for row in rows if row['anchor'] not in original_ids]
            if len(added) != 1:
                raise RuntimeError('Expected one new note from supplemental recall')
            hit = added[0]
            anchor, quote = hit['anchor'], hit['content']
            if anchor != records[1].id or quote != records[1].content:
                raise RuntimeError('The expected note was not recovered')
            forged = quote.replace('Monday', 'Friday')

            def check(text: str) -> dict:
                return post(port, token, MEMORY_ANSWER_PATH, {
                    'text': text, 'cites': [{'anchor': anchor, 'quote': text}],
                })

            valid, invalid = check(quote), check(forged)
            if (valid['state'] != 'citations_verified' or valid['valid'] != 1 or
                    invalid['state'] != 'citations_unverifiable' or
                    invalid['citations'][0]['reason'] != 'quote_not_verbatim'):
                raise RuntimeError('Citation verification failed')

        reopened = AnchorLedger(path, key)
        intact, failed_at = reopened.verify_chain()
        if not intact or len(reopened) != len(records) or reopened.get(anchor) != records[1]:
            raise RuntimeError(f'Signed ledger did not round-trip (failure at {failed_at})')
        # The kernel checks a claim with an explicit offset, independently of the API.
        exact = enforce(reopened, Claim(Citation(anchor, 0, quote)))
        altered = enforce(reopened, Claim(Citation(anchor, 0, forged)))
        if (exact.verdict, altered.verdict, altered.rejected_cause) != ('verified', 'rejected', 'verbatim'):
            raise RuntimeError('Unexpected enforcement verdicts')
        return {
            'question': question, 'bm25_first': initial[0]['content'], 'recall': stats,
            'anchor': anchor, 'quote': quote, 'citation': valid['state'],
            'forged_citation': invalid['citations'][0]['reason'],
            'enforce': exact.verdict, 'forged_enforce': altered.verdict,
            'reopened_records': len(reopened), 'chain_verified': intact,
        }


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
