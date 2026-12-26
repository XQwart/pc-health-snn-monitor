"""Evaluate the head alone on KNP memory streams. Time axis is explicit."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import altai_hardware as ah
from export_native_altai import quantize_head_weights
from native_classifier import DEFAULT_BACKEND, _class_metrics, runtime_env
from multitick_head import SOURCE, TICKS, load_data


def make_spec(weights, thresholds, ticks, *, partitioned=False):
    # A negative boundary pulse zeroes residual charge without emitting spikes.
    # Reuse the largest existing magnitude to stay within four magnitudes.
    pre, post = np.nonzero(weights)
    strength = np.abs(weights).max(0)
    resets = (thresholds + strength - 1) // strength if ticks > 1 else np.zeros_like(thresholds)
    n_in = len(weights) + int(resets.max())
    # A partitioned population may span cores, but each neuron must fit.
    lines = int((np.count_nonzero(weights, axis=0) + resets).max()) if partitioned else n_in
    if lines > 512 or (thresholds + np.maximum(weights, 0).sum(0)).max() > 32767:
        raise ValueError('input line or potential budget exceeded')
    extra_pre = np.concatenate([np.arange(n) for n in resets]) + len(weights)
    extra_post = np.repeat(np.arange(len(thresholds)), resets)
    pop = ah.AltAIPopulationSpec('head',len(thresholds),thresholds,0,
                                negative_activation_threshold=0,do_not_save=ticks==1)
    proj = ah.AltAIProjectionSpec('readout','input','head',np.r_[pre,extra_pre],
                                 np.r_[post,extra_post],
                                 np.r_[weights[pre,post],-strength[extra_post]])
    return ah.AltAINetworkSpec(n_in,[pop],[proj],'head')


def present(memory, n_in, ticks):
    period = ticks + int(ticks > 1)
    data = np.zeros((len(memory),period,n_in),np.uint8)
    data[:,:ticks,:memory.shape[1]] = memory[:,None,:]
    if ticks > 1:
        data[:,ticks,memory.shape[1]:] = 1
    return data.reshape(-1,n_in)


def spike_counts(current, threshold, ticks):
    # At constant current and hard reset the period is ceil(threshold/current).
    interval = (threshold-1)//np.maximum(current,1)+1
    return np.where(current>0, ticks//interval, 0)


def calibrate(memory, weights, labels, ticks):
    x = (memory.astype(np.int32) @ weights).reshape(-1,5,10)
    cap = 176 * np.abs(weights).max(0).reshape(5,10).min(1)
    def score(votes):
        cm = np.bincount(labels*5+votes.argmax(1),minlength=25).reshape(5,5)
        return (2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()
    starts = [np.ones(5,dtype=int)]
    for q in (.90,.99,.999,1.0):
        starts.append(np.clip((np.quantile(x.max(2),q,axis=0)*ticks).astype(int)+1,1,cap))
    tables = []
    for j in range(5):
        vals = np.unique(np.clip(x[:,j],0,None))
        grid = np.unique(np.clip(np.outer(vals,np.arange(1,ticks+1))+1,1,cap[j]))
        if len(grid)>64:
            grid = grid[np.linspace(0,len(grid)-1,64).astype(int)]
        tables.append([(t,spike_counts(x[:,j],t,ticks).sum(1)) for t in grid])
    best = -1
    for initial in starts:
        trial = initial.copy()
        votes = spike_counts(x,trial[None,:,None],ticks).sum(2)
        cur = score(votes)
        for _ in range(4):
            old = cur
            for j in range(5):
                for t,col in tables[j]:
                    votes[:,j] = col
                    value = score(votes)
                    if value > cur+1e-12:
                        cur,trial[j] = value,t
                votes[:,j] = spike_counts(x[:,j],trial[j],ticks).sum(1)
            if cur == old:
                break
        if cur > best:
            best, selected = cur,trial
    return np.repeat(selected,10).astype(np.int32)


def metrics(counts, labels):
    votes = counts.reshape(-1,5,10).sum(2)
    pred = votes.argmax(1)
    out = _class_metrics(pred,labels)
    out['silence'] = float((votes.max(1)==0).mean())
    out['mean_spikes'] = float(votes.sum(1).mean())
    for k in (3,4):
        out[str(k)] = dict(tp=int(((labels>=k)&(pred>=k)).sum()),
                           fp=int(((labels<k)&(pred>=k)).sum()))
    return out


def evaluate(source, dest, ticks, frozen, recalibrate=False):
    dest.mkdir(exist_ok=True,parents=True)
    if frozen or recalibrate:
        z = np.load(source/'altai_spec.npz')
        w = np.zeros((336,50),dtype=np.int32)
        w[z['proj_1_pre'],z['proj_1_post']] = z['proj_1_weight']
        th = z['pop_1_thr']
    else:
        z = np.load(dest/'trained.npz')
        w,_ = quantize_head_weights(z['weights'],head_mask=z['head_mask'])
    if not frozen:
        mem,y = load_data(source,'cal')
        th = calibrate(mem,w,y,ticks)
    spec = make_spec(w,th,ticks)
    ah.save_altai_spec(spec, dest/'head_spec.npz')
    audit = ah.audit_altai_network(spec)
    assert audit['within_8bit_weights'] and audit['within_4_unique_weights']
    report = dict(head_only=True, active_ticks=ticks, reset_ticks=int(ticks>1),
                  frozen=frozen or recalibrate, calibrated=not frozen, thresholds=th[::10].tolist(), head_audit=audit)
    for split in ('cal','val','test'):
        memory,labels = load_data(source,split)
        data = present(memory,spec.n_inputs,ticks)
        raw = ah.run_knp_altai_network(spec,data,backend_path=str(DEFAULT_BACKEND))
        frames = raw.reshape(len(memory),-1,50)
        if ticks>1:
            assert not frames[:,ticks].any()
        current = memory.astype(np.int32) @ w
        charge = np.zeros_like(current)
        for step in range(ticks):
            charge = np.maximum(0,charge+current)
            firing = charge>=th
            np.testing.assert_array_equal(frames[:,step],firing)
            charge[firing] = 0
        counts = frames[:,:ticks].sum(1)
        np.testing.assert_array_equal(counts,spike_counts(current,th,ticks))
        np.savez_compressed(dest/f'{split}.npz',spikes=frames[:,:ticks],labels=labels)
        report[split] = {}
        for n in (TICKS if frozen else [ticks]):
            result = metrics(frames[:,:n].sum(1),labels)
            if frozen and n == 1:
                ref = json.loads((source/'quantized_metrics.json').read_text())['quantized'][split]
                assert result['confusion_matrix']==ref['confusion_matrix']
            report[split][str(n)] = result
            print(dest.name, split,n,round(result['macro_f1'],4),round(result['silence'],4),flush=True)
    report['mismatched_spikes'] = 0
    (dest/'metrics.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    env = runtime_env()
    if os.environ.get('LD_LIBRARY_PATH') != env['LD_LIBRARY_PATH'] and not os.environ.get('KNP_HEAD_ENV'):
        env['KNP_HEAD_ENV'] = '1'
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--ticks',type=int,choices=TICKS,required=True)
    p.add_argument('--output',type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--frozen',action='store_true')
    mode.add_argument('--recalibrate',action='store_true')
    a=p.parse_args()
    if a.frozen and a.ticks!=15:
        p.error('use 15 ticks to evaluate all frozen prefixes')
    prefix = 'cal' if a.recalibrate else 't'
    name = ('frozen' if a.frozen else f'{prefix}{a.ticks}')+f'_s{a.seed}'
    evaluate(SOURCE/f'w10_s{a.seed}',a.output/name,a.ticks,a.frozen,a.recalibrate)
