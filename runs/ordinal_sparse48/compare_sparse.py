"""Check native and exported graphs. Run from project root with .venv-knp."""
from pathlib import Path
import json

import numpy as np
from native_classifier import decode_ordinal, ordinal_votes, sparse_head_mask

root = Path(__file__).resolve().parent
dense = Path('runs/ordinal_4x8')
def read(path):
    return json.loads(path.read_text())

def summarize(m):
    cm = np.array(m['confusion_matrix'])
    out = {'macro_f1': m['macro_f1'], 'invalid': m['invalid_code_share']}
    for k in [3, 4]:
        tp = int(cm[k:, k:].sum())
        fp = int(cm[:k, k:].sum())
        out[str(k)] = dict(tp=tp, fp=fp, fn=int(cm[k:, :k].sum()))
    return out

def check(path, fanin, seed):
    run = read(path/'run.json')
    audit = read(path/'altai_spec_audit.json')
    assert audit['passed'] and read(path/'reset_check.json')['passed']
    q = read(path/'quantized_metrics.json')['quantized']
    item = dict(epoch=run['selected_epoch'], changed=run['changed_synapses'],
                total=audit['total_synapses'], seed=seed, fanin=fanin)
    if fanin < 336:
        mask = sparse_head_mask(336, 32, fanin, seed)
        assert run['total_plastic_synapses'] == 32*fanin
        assert item['total'] == 1608 + 32*fanin
        with np.load(path/'knp_final_weights.npz') as final:
            np.testing.assert_array_equal(final['head_mask'], mask)
            assert not final['weights'][~mask].any()
        with np.load(path/'weight_history.npz') as hist:
            for epoch in range(1, 6):
                assert not hist[f'epoch_{epoch:02d}'][~mask].any()
        with np.load(path/'altai_spec.npz') as spec:
            pre, post = np.nonzero(mask)
            np.testing.assert_array_equal(pre, spec['proj_1_pre'])
            np.testing.assert_array_equal(post, spec['proj_1_post'])
        old = dense / ('pop' if seed == 0 else f'pop{seed}')
        with np.load(path/'knp_initial_weights.npz') as init, np.load(old/'knp_initial_weights.npz') as ref:
            np.testing.assert_array_equal(init['weights'], ref['weights']*mask)
    for split in ['fit', 'cal', 'val', 'test']:
        assert q[split]['exported_knp_vs_numpy_mismatches'] == 0
        assert q[split]['exported_knp_vs_quantized_readout_mismatches'] == 0
        filename = f'{split}_output_spikes.npz'
        with np.load(path/'eval'/filename) as data, np.load(dense/'base'/'eval'/filename) as base:
            for key in ('target_bits', 'target_classes', 'knp_memory_spikes'):
                np.testing.assert_array_equal(data[key], base[key])
            x = data['output_spikes']
            size = x.shape[1]//4
            with np.load(path/f'{split}_events.npz') as events:
                np.testing.assert_array_equal(events['teacher_bits'], np.repeat(data['target_bits'],size,axis=1))
            if split == 'fit':
                continue
            m = read(path/f'{split}_metrics.json')
            assert m['knp_vs_numpy_readout_mismatches'] == m['knp_memory_vs_numpy_mismatches'] == 0
            votes = x.reshape(-1,4,size).sum(axis=2)
            diff = decode_ordinal(ordinal_votes(x)) != decode_ordinal(base['output_spikes'])
            item[split] = dict(float=summarize(m), quantized=summarize(q[split]),
                               different_classes=int(diff.sum()),
                               divided_votes=((votes>0)&(votes<size)).sum(axis=0).tolist())
    return item

if __name__ == '__main__':
    rows = {}
    for fanin in (336, 168, 84, 42):
        for seed in range(3):
            path = (dense/('pop' if not seed else f'pop{seed}') if fanin == 336
                    else root/f'f{fanin}_s{seed}')
            rows[path.name] = check(path, fanin, seed)
    rows['base'] = check(dense/'base', 336, 0)
    (root/'comparison.json').write_text(json.dumps(rows, indent=2)+'\n')
