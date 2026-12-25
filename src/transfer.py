"""Run frozen checkpoints on common classes. Never select on these scores."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import formal as f
from extend import ALL, SEEDS, folder, init
from pilot import metrics, confusion

OUT=Path('runs/expanded')
CAM=[3,4,1,0]
EXT=[0,1,2,10]
PRED=np.full(256,4,np.uint8)
PRED[CAM]=np.arange(4)
PRED[255]=255
GT=np.full(256,4,np.uint8)
GT[EXT]=np.arange(4)
GT[255]=255


def external(name):
    """Exact Dark Zurich letterbox. Ignore padding in both external evaluations."""
    xs,ys=[],[]
    def add(x,y,inv=None):
        assert x.size==y.size and x.width*9==x.height*16
        xs.append(np.array(x.convert('RGB').resize((384,216),Image.Resampling.BILINEAR)))
        b=GT[np.asarray(y.resize((384,216),Image.Resampling.NEAREST))]
        if inv is not None:
            b[np.asarray(inv.resize((384,216),Image.Resampling.NEAREST))==1]=255
        ys.append(b)

    if name=='DZ':
        with zipfile.ZipFile('data/night/dz.zip') as z,open('splits/night.csv') as file:
            for row in csv.DictReader(file):
                add(*(Image.open(io.BytesIO(z.read(row[k]))) for k in ('image','mask','invalid')))
        assert len(xs)==50
    else:
        with open('splits/bdd.csv') as file:
            for i,r in enumerate(csv.DictReader(file)):
                assert (r['subset']=='low')==(i<60)
                pair=[]
                for ext,key in [('jpg','image_sha'),('png','mask_sha')]:
                    data=Path('data/bdd',r['id']+'.'+ext).read_bytes()
                    assert hashlib.sha256(data).hexdigest()==r[key]
                    pair.append(Image.open(io.BytesIO(data)))
                add(*pair)
        assert len(xs)==240
    x=torch.tensor(np.stack(xs),device='cuda').float()/255
    x=torch.nn.functional.pad(x.permute(0,3,1,2),(0,0,36,36))
    return ((x-f.mean[None,:,None,None])/f.std[None,:,None,None]).contiguous(memory_format=torch.channels_last),np.stack(ys)


def common(y,p):
    m=confusion(y,p,5)
    assert m.sum()==(y!=255).sum()
    values=metrics(m)['iou'][:4]
    assert None not in values
    return dict(matrix=m.tolist(),iou=values,miou=sum(values)/4)


@torch.inference_mode()
def inference(net,data,mode):
    x,y=data
    outputs=[]
    traces=[]
    if net.fusion and net.fusion.mode=='A6':
        net.fusion.control=mode
        net.fusion.capture=True
    for b in x.split(4):
        outputs.append(net(b).argmax(1)[:,36:252].byte())
        if net.fusion and net.fusion.capture:
            t=net.fusion.trace
            if mode!='off':
                assert (t['gate']*t['demand']<=t['budget']+1e-5).all()
            traces.append(torch.cat([t[k] for k in ['risk','budget','proposed','gate','demand']],1))
    pred=PRED[torch.cat(outputs).cpu().numpy()]
    trace=torch.cat(traces).cpu().numpy() if traces else None
    return pred,trace


def trace_stats(t):
    # Cell centers of rows 1..7 lie in the content region.
    r,b,p,g,d=t[:,:,1:8,:].transpose(1,0,2,3)
    return {k:float(v.mean()) for k,v in dict(risk=r,budget=b,proposed=p,gate=g,
             capped=g<p-1e-6,actual_change=g*d).items()}


def evaluate(seed,group,cam,external_data):
    f.root=folder(seed)
    net,epoch=f.restore(group)
    h=json.loads((f.root/group/'verified.json').read_text())
    assert epoch==h['epoch']
    rec=dict(seed=seed,group=group,epoch=epoch,params=sum(p.numel() for p in net.parameters()))
    scores,preds=f.evaluate(net,cam,[1,1.5,2,2.5])
    rec['cam11']=scores
    labels=PRED[cam[1].cpu().numpy()]
    rec['cam4']={key:common(labels,PRED[p]) for key,p in zip(scores,preds)}
    for key in scores:
        assert np.allclose(np.array(scores[key]['iou'])[CAM],rec['cam4'][key]['iou'])
    if seed==42 and group in ALL[:4]:
        assert scores==json.loads((f.root/group/'test.json').read_text())
    if seed==42:
        np.save(OUT/(group+'_cam.npy'),preds[2])
    rec['transfer']={}
    for mode in (['normal','off','uniform','shuffle'] if group=='A6' else ['normal']):
        record={}
        for key,data in external_data.items():
            p,t=inference(net,data,mode)
            targets=[(key,len(p))]+([('low',60)] if key=='BDD' else [])
            for name,n in targets:
                s=common(data[1][:n],p[:n])
                if t is not None:
                    s['trace']=trace_stats(t[:n])
                record[name]=s
            if mode=='normal' and seed==42:
                np.save(OUT/(group+'_'+key+'.npy'),p)
                if t is not None:
                    np.save(OUT/('trace_'+key+'.npy'),t)
        rec['transfer'][mode]=record
    if seed==42 and group in ALL[:4]:
        orig=json.loads(Path('runs/night/scores.json').read_text())['scores'][group]
        assert rec['transfer']['normal']['DZ']['matrix']==orig['matrix']
    path=OUT/f'{seed}_{group}.json'
    path.with_suffix('.tmp').write_text(json.dumps(rec))
    path.with_suffix('.tmp').replace(path)
    print(seed,group,epoch,round(scores['2']['miou'],4),
          [round(rec['transfer']['normal'][k]['miou'],4) for k in ['DZ','BDD','low']],flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    init()
    assert all((folder(s)/g/'verified.json').exists() for s in SEEDS for g in ALL)
    cam=f.dataset('test')
    ext={k:external(k) for k in ('DZ','BDD')}
    for name,(x,y) in ext.items():
        np.save(OUT/(name+'_gt.npy'),y)
        np.save(OUT/(name+'_rgb.npy'),((x.permute(0,2,3,1)[:,36:252]*f.std+f.mean)*255).round().byte().cpu().numpy())
    for seed in SEEDS:
        for group in ALL:
            evaluate(seed,group,cam,ext)
