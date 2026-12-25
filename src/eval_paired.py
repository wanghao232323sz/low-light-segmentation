"""Evaluate A3 and its three continuations; one network and one batch on GPU."""
import csv
import hashlib
import json
import numpy as np
from PIL import Image
import torch
from paired import GROUPS,OUT,SEEDS,folder,init
import formal as f
from transfer import GT,PRED,common
from pilot import confusion,metrics

MODELS=('A3',)+GROUPS
CACHE=f.Path('runs/expanded')


def holdout():
    with open('splits/bdd_holdout.csv') as file:
        rows=list(csv.DictReader(file))
    with open('splits/bdd.csv') as file:
        previous=list(csv.DictReader(file))
    assert len(rows)==240 and len({r['image_sha'] for r in rows+previous})==480
    xs,ys=[],[]
    for i,r in enumerate(rows):
        assert (i<60)==(r['subset']=='low')
        for ext,k in [('jpg','image_sha'),('png','mask_sha')]:
            p=f.Path('data/bdd',r['id']+'.'+ext)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r[k]
            with Image.open(p) as im:
                if ext=='jpg':
                    xs.append(np.asarray(im.convert('RGB').resize((384,216),Image.Resampling.BILINEAR)))
                else:
                    ys.append(GT[np.asarray(im.resize((384,216),Image.Resampling.NEAREST))])
    return np.stack(xs),np.stack(ys)


@torch.inference_mode()
def predict(net,x,gamma=1):
    result=[]
    for b in torch.from_numpy(x).split(4):
        raw=(b.cuda().float()/255).pow(gamma)
        height=raw.shape[1]
        pad=(288-height)//2
        raw=torch.nn.functional.pad(raw.permute(0,3,1,2),(0,0,pad,pad))
        t=((raw-f.mean[None,:,None,None])/f.std[None,:,None,None]).contiguous(memory_format=torch.channels_last)
        result.append(net(t).argmax(1)[:,pad:pad+height].byte().cpu().numpy())
    return np.concatenate(result)


def measure(s,g,cam,ext):
    f.root=folder(s)
    net,epoch=f.restore(g)
    assert json.loads((f.root/g/'verified.json').read_text())['epoch']==epoch
    x,y=cam
    rec={'group':g,'seed':s,'epoch':epoch,'params':sum(p.numel() for p in net.parameters())}
    for gamma in (1,1.5,2,2.5):
        p=predict(net,x,gamma)
        rec['cam'+str(gamma)]=metrics(confusion(y,p))
        if gamma==1:
            orig=p
        if gamma==2:
            valid=y!=255
            rec['disagree']=float((orig[valid]!=p[valid]).mean())
            rec['cam4']=common(PRED[y],PRED[p])
    for key,(x,y) in ext.items():
        p=PRED[predict(net,x)]
        rec[key]=common(y,p)
        if key in ('BDD','fresh'):
            rec[key+'_low']=common(y[:60],p[:60])
        if key=='fresh' and s==42:
            np.save(OUT/(g+'.npy'),p[:60])
    if g=='A3':
        old=json.loads((CACHE/f'{s}_A3.json').read_text())
        for name,v in old['cam11'].items():
            assert v['matrix']==rec['cam'+name]['matrix']
        for name in ('DZ','BDD','low'):
            assert old['transfer']['normal'][name]['matrix']==rec['BDD_low' if name=='low' else name]['matrix']
    path=OUT/f'{s}_{g}.json'
    path.with_suffix('.tmp').write_text(json.dumps(rec))
    path.with_suffix('.tmp').replace(path)
    print(s,g,epoch,*(round(rec[k]['miou']*100,2) for k in ['cam1','cam2','DZ','fresh','fresh_low']),flush=True)


if __name__=='__main__':
    init()
    OUT.mkdir(exist_ok=True)
    assert all((folder(s)/g/'verified.json').exists() for s in SEEDS for g in MODELS)
    cam=tuple(a.cpu().numpy() for a in f.dataset('test'))
    torch.cuda.empty_cache()
    ext={k:tuple(np.load(CACHE/f'{k}_{t}.npy') for t in ('rgb','gt')) for k in ('DZ','BDD')}
    ext['fresh']=holdout()
    for s in SEEDS:
        for g in MODELS:
            measure(s,g,cam,ext)
