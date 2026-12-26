"""Replay frozen KNP memory responses, one additional KNP STDP epoch per head."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from native_classifier import run_helper, DEFAULT_BACKEND

SOURCE = Path('runs/column_wta_5x10')
TICKS = (1, 5, 10, 15)


def load_data(source, split):
    with np.load(source/'eval'/f'{split}_output_spikes.npz') as data:
        return data['knp_memory_spikes'], data['target_classes']


def train(source, out, ticks, runner=None):
    out.mkdir(parents=True, exist_ok=True)
    memory, labels = load_data(source, 'fit')
    src = source / 'knp_workdir'
    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        config = dict(line.split() for line in (src/'config.txt').read_text().splitlines())
        # Identity relays preserve the original two-tick teacher alignment.
        config.update(n_inputs=336, memory_do_not_save=1, memory_leak_rev=0,
                      head_do_not_save=int(ticks == 1), presentation_ticks=ticks,
                      backend_path=DEFAULT_BACKEND)
        (wd/'config.txt').write_text(''.join(f'{k} {v}\n' for k,v in config.items()))
        for name in ('head_d_h.f32','head_mask.u8','teacher_dopa_w.f32'):
            shutil.copyfile(src/name, wd/name)
        for key in ('pre','post'):
            np.arange(336, dtype=np.int32).tofile(wd/f'i2m_{key}.i32')
        np.ones(336,dtype=np.float32).tofile(wd/'i2m_weight.f32')
        with (wd/'train.txt').open('w') as f:
            for x, label in zip(memory, labels):
                prefix = ' '.join(map(str,np.flatnonzero(x)))+' | '
                f.write((prefix + '0 '*49+'0\n')*(ticks-1))
                f.write(prefix+' '.join(str(int(j//10==label)) for j in range(50))+'\n')
        shutil.copyfile(src/'final_selected_weights.f32', wd/'initial.f32')
        run_helper(['train-epoch',wd,wd/'initial.f32',wd/'train.txt',
                    wd/'trained.f32',wd/'spikes',1,1,'head'], runner=runner)
        relays = np.fromfile(wd/'spikes.mem.u8',np.uint8).reshape(len(memory),ticks,336)
        assert np.all(relays == memory[:,None,:])
        spikes = np.fromfile(wd/'spikes',np.uint8).reshape(len(memory),ticks,50)
        assert spikes[:,-1].all(), 'teacher pulse did not reset all neurons'
        weights = np.fromfile(wd/'trained.f32',np.float32).reshape(336,50)
        with np.load(source/'knp_final_weights.npz') as init:
            mask = init['head_mask']
            assert np.isfinite(weights).all() and not weights[~mask].any()
            changed = int((np.abs(weights-init['weights'])>1e-7).sum())
            assert changed > 0
        np.savez_compressed(out/'trained.npz',weights=weights,head_mask=mask)
        stats = dict(ticks=ticks, fit_windows=len(memory), changed=changed,
                     matched_relays=True, final_teacher_reset=True, additional_epochs=1)
        (out/'training.json').write_text(json.dumps(stats,indent=2))
        print(out,stats,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--ticks',type=int,choices=TICKS,required=True)
    parser.add_argument('--runner',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    train(SOURCE/f'w10_s{args.seed}',args.output/f't{args.ticks}_s{args.seed}',args.ticks,args.runner)
