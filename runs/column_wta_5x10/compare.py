"""Run from repository root with PYTHONPATH=packages/knp_forecast/src."""
import json
from pathlib import Path
import numpy as np
from native_classifier import column_rewards, column_votes

root = Path(__file__).resolve().parent
base = Path('runs/ordinal_4x8/base')
sparse = Path('runs/ordinal_sparse48')

def read(path):
    return json.loads(path.read_text())

def summarize(m):
    cm = np.asarray(m['confusion_matrix'])
    result = {k: m[k] for k in ('macro_f1', 'class_f1', 'class_accuracy', 'silence', 'active_ties') if k in m}
    for k in [3,4]:
        result[str(k)] = dict(tp=int(cm[k:,k:].sum()), fp=int(cm[:k,k:].sum()), fn=int(cm[k:,:k].sum()))
    return result

def check(path):
    run = read(path/'run.json')
    winners = run.get('column_winners')
    seed = run['seed']
    audit = read(path/'altai_spec_audit.json')
    assert audit['passed'] and read(path/'reset_check.json')['passed']
    quantized = read(path/'quantized_metrics.json')['quantized']
    item = dict(seed=seed, winners=winners, epoch=run['selected_epoch'], changed=run['changed_synapses'],
                neurons=audit['total_neurons'], synapses=audit['total_synapses'])
    if winners:
        assert run['total_plastic_synapses']==4200 and audit['total_synapses']==5808
        control = root/f'w10_s{seed}'
        with np.load(path/'knp_initial_weights.npz') as start, np.load(control/'knp_initial_weights.npz') as ref:
            for key in ['weights','head_mask']:
                np.testing.assert_array_equal(start[key], ref[key])
            mask = start['head_mask']
            assert (mask.sum(0)==84).all()
        with np.load(path/'altai_spec.npz') as spec:
            pre,post=np.nonzero(mask)
            np.testing.assert_array_equal(pre,spec['proj_1_pre'])
            np.testing.assert_array_equal(post,spec['proj_1_post'])
        with np.load(path/'eval/fit_output_spikes.npz') as data, np.load(path/'weight_history.npz') as history:
            memory = data['knp_memory_spikes']
            labels = data['target_classes']
            if winners == 2:
                probe = np.fromfile(path/'knp_workdir/fit_probe.u8.mem.u8',np.uint8).reshape(memory.shape)
                np.testing.assert_array_equal(probe,memory)
            for epoch in range(1,6):
                previous = history['initial' if epoch==1 else f'epoch_{epoch-1:02d}']
                assert not history[f'epoch_{epoch:02d}'][~mask].any()
                if winners==2:
                    with np.load(path/f'rewards_{epoch:02d}.npz') as log:
                        rewards=log['rewards']
                    expected=column_rewards(memory,previous,labels,2,[seed,epoch])
                    np.testing.assert_array_equal(rewards,expected)
                    np.testing.assert_array_equal(column_votes(rewards),np.eye(5)[labels]*2)
                else:
                    with np.load(path/'fit_events.npz') as events:
                        np.testing.assert_array_equal(column_votes(events['teacher_bits']),np.eye(5)[labels]*10)
    for split in ['fit','cal','val','test']:
        q = quantized[split]
        assert q['exported_knp_vs_numpy_mismatches']==q['exported_knp_vs_quantized_readout_mismatches']==0
        f = f'{split}_output_spikes.npz'
        with np.load(base/'eval'/f) as ref, np.load(path/'eval'/f) as data:
            for key in ['knp_memory_spikes','target_classes']:
                np.testing.assert_array_equal(data[key],ref[key])
            if split=='fit':
                continue
            m=read(path/f'{split}_metrics.json')
            assert m['knp_vs_numpy_readout_mismatches']==m['knp_memory_vs_numpy_mismatches']==0
            if winners:
                votes=column_votes(data['output_spikes'])
                cm=np.bincount(5*data['target_classes']+votes.argmax(1),minlength=25).reshape(5,5)
                np.testing.assert_array_equal(m['confusion_matrix'],cm)
            item[split]=dict(float=summarize(m),quantized=summarize(q))
    return item

if __name__=='__main__':
    rows={'base':check(base)}
    for seed in range(3):
        rows[f'ordinal_{seed}']=check(sparse/f'f84_s{seed}')
        for winners in (10,2):
            name=f'w{winners}_s{seed}'
            rows[name]=check(root/name)
    (root/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
