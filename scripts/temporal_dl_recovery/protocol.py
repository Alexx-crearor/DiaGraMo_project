"""Full-coverage input adapters and locked protocol for temporal recovery."""
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ENGINE = ROOT / 'scripts/temporal_engineering'
sys.path.insert(0, str(ENGINE))
from study import cohort, groups, np, pd, sha, signature, write
from raw_temporal_v2_training import build_model, tensor as original_tensor
from raw_temporal_v2_common import CACHE, DEVICE, torch
from diagramo.temporal.dataset import TrainNormalizer, collate_people, load_person
from diagramo.temporal.segmentation import groups as chunks
from scaling_data import batch, metadata, samples, train_normalizer
from scaling_model import Scale, ScalingModel

LOCAL = ROOT / 'data/derived/temporal_dl_recovery'
OUT = ROOT / 'results/temporal_dl_recovery'
HISTORY = json.loads((ROOT/'configs/raw_temporal_v2/phase4_lite.json').read_text())
PHASES = {
    'phase1': ('B2-D5-T2','B0-Duration-T0','B1-Stroke-T2','B1-Stroke-T0'),
    'phase2': ('E1-D5-Matched','E3-Ordered','E4-Multiscale','E5-Duration-CrossTask'),
}
MILESTONES = (8,22,50,100,150)
MIN_EPOCHS = 50
PATIENCE = 25
MAX_INITIAL = 150

def ids():
    return cohort()[0]['ids']

@lru_cache(maxsize=1)
def legacy_stats():
    with np.load(CACHE/'statistics.npz') as f:
        return f['statistics']

def recipe(name, fold):
    if name.startswith('B2'):
        record = pd.read_csv(ROOT/'results/temporal_engineering/D2/Selections.csv').set_index('fold').loc[fold]
        fall = json.loads(record.parameters)
        return fall['lr'], fall['decay'], True
    return HISTORY['training']['learning_rate'], HISTORY['training']['weight_decay'], name.startswith('E')

def input_normalizer(name, train):
    if name.endswith('T0'):
        return TrainNormalizer().fit(legacy_stats(), train, ids()[train])
    return train_normalizer(train, DEVICE)

def make_model(name, checkpointing, chunk):
    if name.startswith(('B0','B1')):
        key = 'duration' if name.startswith('B0') else 'stroke_transformer'
        spec = HISTORY['candidates'][key]['architecture'].copy()
        if key == 'stroke_transformer':
            spec['local_chunk_windows'] = chunk
        return build_model(spec)
    if name.startswith(('B2','E1')):
        return ScalingModel(Scale(coverage='all'),checkpointing=checkpointing)
    from repair import Repaired
    return Repaired(name,checkpointing=checkpointing,window_chunk=chunk)

def t2_legacy(index, norm):
    path,(length, task, segment, relation, _) = metadata(int(index))
    arr = torch.as_tensor(samples(path),device=DEVICE).float()
    length_gpu = torch.as_tensor(length,device=DEVICE)
    valid = torch.arange(arr.shape[1],device=DEVICE)[None,:]<length_gpu[:,None]
    arr = ((arr-norm[0])/norm[1]).clamp(-10,10).masked_fill(~valid[:,:,None],0)
    start = np.r_[True,np.diff(segment)!=0]
    task_stroke = task[start]
    frame = chunks(task_stroke,32)
    fields = dict(length=length,patch_task=task,patch_segment=segment,segment_task=task_stroke,
                  task_groups=frame, task_group_task=task_stroke[frame[:,0]],segment_relation=relation)
    item = {k:torch.as_tensor(v,device=DEVICE) for k,v in fields.items()}
    return dict(item,x=arr.transpose(1,2).contiguous(),sample_mask=valid)

def input_batch(name, indices, norm):
    if name.startswith(('B0','B1')):
        items = [original_tensor(ids()[i], norm) if name.endswith('T0') else t2_legacy(i,norm) for i in indices]
        points = sum(int(a['length'].sum()) for a in items)
        windows = sum(len(a['length']) for a in items)
        available = [expected(name,i) for i in indices]
        assert (points,windows)==tuple(map(sum,zip(*available)))
        return collate_people(items),points,windows
    data = batch(indices,'all',DEVICE,norm)
    assert data['points']==data['all_points'] and data['windows']==data['all_windows']
    if not name.startswith(('B2','E1')):
        data['relation']=torch.cat([torch.as_tensor(metadata(int(i))[1][3],device=DEVICE) for i in indices])
    return data,data['points'],data['windows']

@lru_cache(maxsize=1032)
def expected(name,index):
    if name.endswith('T0'):
        length=load_person(str(CACHE),str(ids()[index]))['length']
    else:
        length=metadata(int(index))[1][0]
    return int(length.sum()),len(length)
