import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/pat/Projects/larql-research/exploratory-natural-fact-edit/target-context-probe-20261021')


def read(path):
    return json.loads(path.read_text())


def verify():
    summary = read(ROOT / 'summary.json')
    session = read(ROOT / 'session.json')
    assert summary['status'] != 'incomplete' and summary['child_returncode'] == 0
    assert hashlib.sha256(Path(session['binary']).read_bytes()).hexdigest() == session['binary_sha256']
    events = [json.loads(x) for x in (ROOT / 'events.jsonl').read_text().splitlines()]
    attempts = [e for e in events if e['type'] == 'attempt']
    complete = [e for e in events if e['type'] == 'complete']
    assert len(attempts) == len(complete) == summary['attempted_forwards'] == summary['completed_forwards']
    assert 15 <= len(complete) <= 23
    arrays = [dict(np.load(ROOT / 'results' / step['artifact'])) for step in complete]
    jobs = {e['job']: read(ROOT / 'jobs' / (e['job'] + '.json')) for e in complete}
    target = jobs['000-target-baseline']
    donor = jobs['001-native-helium-donor']
    assert len(target['prompt_ids']) == len(donor['prompt_ids']) == 31
    assert [(i,a,b) for i,(a,b) in enumerate(zip(target['prompt_ids'],donor['prompt_ids'])) if a!=b] == [(14,13076,42404)]
    assert target['seed_ids'] == donor['seed_ids'] and len(target['seed_ids']) == 6
    historical = dict(np.load(ROOT / 'references/natural-baseline.npz'))
    assert all(np.array_equal(arrays[0][k], v) for k, v in historical.items())
    assert complete[0]['top1'] == 236814 and complete[1]['top1'] == 2209
    assert all(np.array_equal(arrays[0][k], v) for k, v in arrays[2].items())
    delta = arrays[1]['prefix_layer21'] - arrays[0]['prefix_layer21']
    stored = dict(np.load(ROOT / 'native-L21-contrast.npz'))
    assert np.array_equal(stored['delta'], delta)
    assert np.array_equal(stored['baseline'], arrays[0]['prefix_layer21'])
    assert np.array_equal(stored['donor'], arrays[1]['prefix_layer21'])
    assert np.all(delta[:14] == 0)
    trial_order = [(gain, positions) for gain in [1,2,4,8] for positions in [[17],[14],list(range(14,25))]]
    hits = []
    records = []
    for ordinal,(attempt,step,z) in enumerate(zip(attempts,complete,arrays)):
        assert attempt['ordinal'] == step['ordinal'] == ordinal and attempt['job'] == step['job']
        job = jobs[step['job']]
        result = read(ROOT / 'results' / (step['job'] + '.json'))
        offset = next(i for i,x in enumerate(result['steps']) if x['ordinal'] == ordinal)
        assert result['steps'][offset] == step
        prior = [x['top1'] for x in result['steps'][:offset]]
        assert attempt['ids'] == job['prompt_ids'] + job['seed_ids'] + prior
        assert step['step'] == attempt['step'] == len(job['seed_ids']) + offset
        assert result['generated_ids'] == job['seed_ids'] + [x['top1'] for x in result['steps']]
        assert z['logits'].shape == (262144,) and int(z['logits'].argmax()) == step['top1']
        assert all(np.isfinite(x).all() for x in z.values())
        for layer in [21,22]:
            assert z[f'prefix_layer{layer}'].shape == (len(attempt['ids']),2560)
        for key in ['kv22_keys','kv22_values']:
            assert z[key].shape == (len(attempt['ids']),512)
        if 3 <= ordinal < 15:
            gain, positions = trial_order[ordinal-3]
            spec = job['intervention']
            assert spec['gain'] == gain and spec['layer'] == 21 and spec['step'] == 6
            assert [x['position'] for x in spec['row_deltas']] == positions
            for row in spec['row_deltas']:
                assert np.array_equal(np.asarray(row['delta'],dtype=np.float32),delta[row['position']])
            wanted = arrays[0]['prefix_layer21'].copy()
            wanted[positions] += np.float32(gain)*delta[positions]
            assert np.array_equal(z['prefix_layer21'],wanted)
            assert job['prompt_ids'] == target['prompt_ids'] and job['seed_ids'] == target['seed_ids']
            assert step['applied_positions'] == positions and step['applied']
            if step['top1'] == 2209:
                hits.append(ordinal)
        records.append(dict(job=step['job'],step=step['step'],token=step['text'],He_minus_H=float(z['logits'][2209]-z['logits'][236814])))
    if hits:
        selected = complete[hits[0]]['job']
        assert summary['selected']['job'] == selected
        continuation_job = jobs['015-selected-continuation']
        assert continuation_job['intervention'] == jobs[selected]['intervention']
        assert continuation_job['prompt_ids'] == target['prompt_ids']
        assert continuation_job['seed_ids'] == target['seed_ids'] + [2209]
        assert continuation_job['max_new_tokens'] == 8
        for step in complete[15:]:
            assert step['applied_positions'] == summary['selected']['positions'] and step['applied']
        if len(complete) < 23:
            assert complete[-1]['top1'] in [1,106]
    else:
        assert len(complete) == 15 and 'selected' not in summary
    report = dict(status='verified_complete',forwards=len(complete),conditions=records,
                  historical_baseline_bit_equal=True,zero_gain_bit_equal=True,
                  all_twelve_candidate_L21_applications_exact=True,
                  all_greedy_tokens_verified=True,He_candidate_ordinals=hits,
                  selected=summary.get('selected'),continuation=summary.get('continuation'),
                  continuation_limit='fixed delta requests and greedy chain verified; no paired unpatched longer-input captures',
                  scope='exploratory natural target with supplied six-token preamble; donor changes entity; no generalization or persistent edit')
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    verify()
