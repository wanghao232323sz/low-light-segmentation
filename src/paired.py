"""Matched continuation from A3. No external or test images in training."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import formal as f
from extend import SEEDS, folder, init

GROUPS=('PairCE','A8','A9')
EPOCHS=6
OUT=Path('runs/paired')


def consistency(clean, dark, x, xd, y, weighted):
    # Teacher is the same network on the clean view, detached only for KL.
    teacher=clean.detach().softmax(1)
    kl=F.kl_div(dark.log_softmax(1),teacher,reduction='none').sum(1)
    valid=y!=255
    weights=valid.float()
    if weighted:
        # Stable teacher and a substantial local exposure drop get priority.
        coeff=x.new_tensor([.299,.587,.114])
        drop=((x-xd)*coeff).sum(-1)
        local=F.avg_pool2d(drop[:,None],15,1,7,count_include_pad=False)[:,0]
        confidence=teacher.gather(1,y.masked_fill(~valid,0)[:,None]).squeeze(1)
        weights=weights*(.05+confidence.square()*(.25+local.clamp_min(0)))
    return (weights*kl).sum()/weights.sum().clamp_min(1e-6)


def train_epoch(model,opt,data,seed,epoch,group):
    model.train()
    x,y=data
    rng=torch.Generator().manual_seed(seed+1000+epoch)
    order=torch.randperm(len(x),generator=rng)
    draws=torch.rand(len(x),2,generator=rng).cuda()
    fields=torch.rand(len(x),1,3,4,generator=rng).cuda()
    log=[]
    for idx in order.split(2):
        raw=x[idx].cuda().float()/255
        label=y[idx].cuda().long()
        flip,u=draws[idx].T
        mask=(flip<.5)[:,None,None]
        raw=torch.where(mask[...,None],raw.flip(2),raw)
        label=torch.where(mask,label.flip(2),label)
        # Global gamma plus spatial variation; matched for every group.
        field=F.interpolate(fields[idx],raw.shape[1:3],mode='bilinear',align_corners=False)
        gamma=(1.25+1.0*u[:,None,None,None]+.7*(field.permute(0,2,3,1)-.5)).clamp(1.05,2.6)
        dark=raw.pow(gamma)
        views=torch.cat([raw,dark])
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(((views-f.mean)/f.std).permute(0,3,1,2))
        logits=logits.float()
        ce=F.cross_entropy(logits,label.repeat(2,1,1),ignore_index=255)
        z,zd=logits.chunk(2)
        kl=consistency(z,zd,raw,dark,label,group=='A9') if group!='PairCE' else ce.new_zeros(())
        loss=ce+.5*kl
        loss.backward()
        opt.step()
        log.append(torch.stack((ce.detach(),kl.detach(),loss.detach()))*len(idx))
    values=torch.stack(log).sum(0)/len(x)
    assert torch.isfinite(values).all()
    return dict(zip(['ce','kl','loss'],values.tolist()))


def run(seed,group,train,val):
    f.root=folder(seed)
    source=f.root/'A3'/'best.pt'
    net,start_epoch=f.restore('A3')
    dest=f.root/group
    dest.mkdir(exist_ok=True,parents=True)
    cfg=dict(group=group,seed=seed,epochs=EPOCHS,cbam=True,base='A3',base_epoch=start_epoch,
             base_sha=hashlib.sha256(source.read_bytes()).hexdigest(),batch_pairs=2,precision='bf16 autocast',
             lr=5e-5,weight_decay=1e-4,lambda_kl=0 if group=='PairCE' else .5,
             weighted=group=='A9',code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    hist=[]
    latest=dest/'latest.pt'
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=True)
        assert ck['config']==cfg
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        hist=ck['history']
        del ck
    (dest/'config.json').write_text(json.dumps(cfg,indent=2))
    for epoch in range(len(hist)+1,EPOCHS+1):
        torch.cuda.reset_peak_memory_stats()
        start=f.clock()
        row=train_epoch(net,opt,train,seed,epoch,group)
        mid=f.clock()
        scores,_=f.evaluate(net,val,[1,2])
        score=sum(s['miou'] for s in scores.values())/2
        row.update(epoch=epoch,scores=scores,score=score,train_s=mid-start,val_s=f.clock()-mid,peak_MiB=f.peak())
        if score>max((r['score'] for r in hist),default=-1):
            f.save(dict(config=cfg,epoch=epoch,model=net.state_dict()),dest/'best.pt')
        hist.append(row)
        f.save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),history=hist),latest)
        (dest/'history.json').write_text(json.dumps(hist))
        print(seed,group,epoch,round(score,5),round(f.clock()-start,2),f.peak(),flush=True)
    best,epoch=f.restore(group)
    assert max(hist,key=lambda r:r['score'])['epoch']==epoch
    assert f.evaluate(best,val,[1,2])[0]==hist[epoch-1]['scores']
    (dest/'verified.json').write_text(json.dumps(hist[epoch-1],indent=2))


if __name__=='__main__':
    init()
    train=tuple(a.cpu() for a in f.dataset('train'))
    torch.cuda.empty_cache()
    val=f.dataset('val')
    for s in SEEDS:
        for g in GROUPS:
            run(s,g,train,val)
