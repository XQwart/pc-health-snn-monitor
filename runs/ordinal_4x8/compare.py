"""Run with PYTHONPATH=packages/knp_forecast/src from repository root."""
import json
from pathlib import Path
import numpy as np
from native_classifier import decode_ordinal, ordinal_votes

root = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

def summarize(m):
    cm = np.array(m['confusion_matrix'])
    out = {'macro_f1':m['macro_f1'], 'invalid':m['invalid_code_share']}
    for k in [3,4]:
        tp = int(cm[k:,k:].sum())
        fp = int(cm[:k,k:].sum())
        out[str(k)] = dict(tp=tp, fp=fp, fn=int(cm[k:,:k].sum()))
    return out

results = {}
for name in ['base','pop','pop1','pop2']:
    path = root / name
    if not (path/'quantized_metrics.json').exists():
        raise FileNotFoundError(path)
    run = read(path/'run.json')
    assert read(path/'reset_check.json')['passed']
    assert read(path/'altai_spec_audit.json')['passed']
    q = read(path/'quantized_metrics.json')['quantized']
    item = dict(epoch=run['selected_epoch'],changed=run['changed_synapses'])
    for split in ['fit','cal','val','test']:
        data = np.load(path/'eval'/f'{split}_output_spikes.npz')
        baseline = np.load(root/'base'/'eval'/f'{split}_output_spikes.npz')
        for key in ('target_bits','target_classes','knp_memory_spikes'):
            np.testing.assert_array_equal(data[key],baseline[key])
        events = np.load(path/f'{split}_events.npz')
        size = data['output_spikes'].shape[1]//4
        np.testing.assert_array_equal(events['teacher_bits'], np.repeat(data['target_bits'],size,axis=1))
        if split == 'fit':
            continue
        m = read(path/f'{split}_metrics.json')
        assert m['knp_vs_numpy_readout_mismatches']==m['knp_memory_vs_numpy_mismatches']==0
        assert q[split]['exported_knp_vs_numpy_mismatches']==q[split]['exported_knp_vs_quantized_readout_mismatches']==0
        x = data['output_spikes']
        votes = x.reshape(-1,4,size).sum(axis=2)
        diff = decode_ordinal(ordinal_votes(x)) != decode_ordinal(baseline['output_spikes'])
        item[split] = dict(float=summarize(m),quantized=summarize(q[split]),
                           different_classes=int(diff.sum()),
                           divided_votes=((votes>0)&(votes<size)).sum(axis=0).tolist())
    results[name] = item
    print(name,item['epoch'],item['test'],[round(item['val'][k]['macro_f1'],5) for k in ['float','quantized']])
(root/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
