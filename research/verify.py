# SPDX-License-Identifier: Apache-2.0
"""Recompute published aggregates and run a fresh signed citation counterexample."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def check(ok, label):
    if not ok:
        raise ValueError(label)


def metrics(name):
    data = ROOT / 'results' / 'aggregate' / (name + '.json')
    return json.loads(data.read_text('utf-8'))['metrics']


def aggregates():
    data = json.loads((HERE / 'transfer.json').read_text('utf-8'))
    n, a, b, won, lost, changes = data['residual_terms']
    sizes = np.asarray(data['questions_by_dialogue'])
    delta = np.asarray(changes)
    check(len(delta) == len(sizes) == 10 and sizes.sum() == n, 'dialogue groups')
    check(b - a == won - lost == delta.sum(), 'paired gains')
    config = data['bootstrap']
    groups = np.random.default_rng(config['seed']).integers(0, len(sizes), (config['draws'], len(sizes)))
    estimates = 100 * delta[groups].sum(axis=1) / sizes[groups].sum(axis=1)
    bounds = np.percentile(estimates, config['percentiles']).round(3).tolist()
    check(bounds == config['percentage_points'], 'cluster bootstrap')
    print(f'LoCoMo: {won} gained, {lost} lost, net {b-a}/{n} = {100*(b-a)/n:.2f} pp, interval {bounds}')
    for key in ('zh_visible_at_12', 'zh_density_forward', 'zh_density_reverse'):
        print(key, [f'{after-before:+d}/{total}' for total, before, after in data[key]])
    e = metrics('enforcement_layer')
    hard, broad = e['tpr_strict'], e['tpr_loose']
    check(hard['n'] == broad['n'] and 0 <= hard['hits'] <= broad['hits'] <= hard['n'], 'nested outcomes')
    print('rejected, downgraded, remaining:', hard['hits'], broad['hits']-hard['hits'], hard['n']-broad['hits'])
    judge = metrics('semantic_judge')
    for field, numerator, denominator in [('agreement', 40, 52), ('consensus_specificity', 10, 17),
                                          ('consensus_strict_sensitivity', 16, 23), ('consensus_lenient_sensitivity', 21, 23)]:
        check(round(numerator / denominator, 3) == judge[field], field)
    stale = metrics('stale')
    for field in ('tpr', 'fpr'):
        check(stale[field + '_hits'] / 400 == stale[field + '_rate'], field)
    print('STALE difference: %.2f pp' % (100 * (stale['tpr_rate'] - stale['fpr_rate'])))


def example():
    from memory_kernel import AnchorLedger
    from planz_api.__main__ import build_service
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'ledger.jsonl'
        key = secrets.token_bytes(32)
        ledger = AnchorLedger(path, key)
        old, new = [ledger.append(text, source_id='sample', episode_id='pickup', turn_index=i, speaker='user')
                    for i, text in enumerate(['Pickup is at the east gate.', 'Pickup moved to the west gate.'])]
        service = build_service({'PLANZ_LEDGER_KEY': key.hex(), 'PLANZ_API_LEDGER_PATH': str(path),
                                 'PLANZ_API_STATE_DIR': folder, 'PLANZ_API_SEARCHER': 'bm25'})
        def validate(record, quote):
            return service.answer_cited('Go to the east gate now.', [{'anchor': record.id, 'quote': quote}])
        exact = validate(old, old.content)
        wrong = validate(new, old.content)
        check(exact['valid'] == 1 and wrong['valid'] == 0, 'source attribution')
        print('Old statement quoted exactly:', exact['state'])
        print('Same quote attributed to the update:', wrong['citations'][0]['reason'])
        print('The verified old quote still directs the reader to the wrong gate today.')


if __name__ == '__main__':
    aggregates()
    example()
