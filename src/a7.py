"""Exploratory A7: training-reference quantile correction with frozen A3."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import pad
import formal as f
from extend import init, SEEDS, folder
from transfer import PRED, common
from pilot import metrics, confusion

out = Path('runs/a7')
modes = ['A3','fixed','adaptive','flip','A7']


def quantiles(x):
    # Use max-channel brightness: max(rgb**g) == max(rgb)**g.
    v = x.amax(-1).flatten(1)
    q = v.new_tensor([.2,.35,.5,.65,.8])
    return torch.quantile(v,q,dim=1).T.clamp(.01,.99)


def exponent(x, ref):
    # Only brighten when at least four of five estimates indicate underexposure.
    ratios = ref.log()/quantiles(x).log()
    median = ratios.median(1).values
    return torch.where((ratios < .95).sum(1)>=4, median.clamp(.45,1), 1.)


def logits(net,x):
    h=x.shape[1]
    b=(288-h)//2
    x=pad(x.permute(0,3,1,2),(0,0,b,b))
    z=net(((x-f.mean[None,:,None,None])/f.std[None,:,None,None]).contiguous(memory_format=torch.channels_last))
    return z[:,:,b:b+h]


@torch.inference_mode()
def run(net, x, y, gamma, ref, external):
    preds={k:[] for k in modes}
    exps=[]
    for a in x.split(4):
        raw=(a.float()/255).pow(gamma)
        e=exponent(raw,ref)
        exps.append(e.cpu().numpy())
        corrected=raw.pow(e[:,None,None,None])
        base=logits(net,raw)
        fixed=logits(net,raw.pow(.7))
        adaptive=logits(net,corrected)
        flip=logits(net,raw.flip(2)).flip(3)
        # Equal compute to the flip control, two views without a third forward pass.
        combined=logits(net,corrected.flip(2)).flip(3)
        for name,z in zip(modes,[base,fixed,adaptive,base+flip,base+combined]):
            preds[name].append(z.argmax(1).byte().cpu().numpy())
    p={k:np.concatenate(v) for k,v in preds.items()}
    if external:
        p={k:PRED[v] for k,v in p.items()}
    return p,np.concatenate(exps)


if __name__=='__main__':
    init()
    out.mkdir(exist_ok=True, parents=True)
    train,_=f.dataset('train')
    ref=torch.cat([quantiles(b.float()/255) for b in train.split(4)]).median(0).values
    (out/'reference.json').write_text(json.dumps(ref.tolist()))
    del train,_
    rows=[]
    for ds in ['cam','DZ','BDD']:
        if ds=='cam':
            x,y=f.dataset('test')
            y=y.cpu().numpy()
        else:
            x=torch.tensor(np.load('runs/expanded/'+ds+'_rgb.npy'),device='cuda')
            y=np.load('runs/expanded/'+ds+'_gt.npy')
        for seed in SEEDS:
            f.root=folder(seed)
            net,epoch=f.restore('A3')
            old=json.loads(Path(f'runs/expanded/{seed}_A3.json').read_text())
            for g in ([1,1.5,2,2.5] if ds=='cam' else [1]):
                p,exps=run(net,x,y,g,ref,ds!='cam')
                for split,n in [(ds,len(y))]+([('low',60)] if ds=='BDD' else []):
                    key='cam'+str(g) if ds=='cam' else split
                    original=old['cam11'][str(g)] if ds=='cam' else old['transfer']['normal'][split]
                    values=[]
                    for mode in modes:
                        r=metrics(confusion(y,p[mode])) if ds=='cam' else common(y[:n],p[mode][:n])
                        if mode=='A3':
                            assert r['matrix']==original['matrix'],(seed,key)
                        values.append(100*r['miou'])
                    rows.append([key,seed,int((exps[:n]<1).sum()),n,*values])
                    print(key,seed,[round(v,2) for v in values],flush=True)
                    if seed==42 and key in ['cam2','DZ']:
                        np.savez_compressed(out/(key+'.npz'),baseline=p['A3'],a7=p['A7'],exponent=exps)
                    with open(out/'scores.csv','w',newline='') as file:
                        csv.writer(file).writerows([['data','seed','adjusted','total',*modes]]+rows)
