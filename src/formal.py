"""Four matched CamVid experiments. Test is a separate command."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from images import read
from model import UNet
from pilot import clock, confusion, metrics, peak

manifest = Path("splits/full.csv")
root = Path("runs/formal")
groups = ["A0","A1","A2","A3"]
seed = 42
epochs = 15
batch = 4


def dataset(split):
    with manifest.open() as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == split]
    assert len(rows) == dict(train=367,val=101,test=233)[split]
    images, labels = map(np.stack, zip(*(read(r) for r in rows)))
    return torch.tensor(images,device="cuda"), torch.tensor(labels,device="cuda")


def forward(net, photos, gamma):
    x = (photos.float()/255).pow(gamma)
    return net(((x-mean)/std).permute(0,3,1,2))


@torch.no_grad()
def evaluate(net, data, gammas):
    net.eval()
    images,labels = data
    result = {}
    predictions = []
    for g in gammas:
        pred = torch.cat([forward(net,b,g).argmax(1).byte() for b in images.split(batch)]).cpu().numpy()
        result[str(g)] = metrics(confusion(labels.cpu().numpy(),pred))
        predictions.append(pred)
    return result,predictions


def train_epoch(net,opt,data,epoch,light):
    net.train()
    images,labels = data
    # Independent epoch generator keeps order, flips and gamma draws matched across groups.
    rng = torch.Generator().manual_seed(seed+epoch)
    order = torch.randperm(len(images),generator=rng)
    draws = torch.rand(len(images),3,generator=rng).cuda()
    losses = []
    for idx in order.split(batch):
        a,b = images[idx],labels[idx]
        flip,dark,u = draws[idx].T
        mask = (flip<.5)[:,None,None]
        a = torch.where(mask[...,None],a.flip(2),a)
        b = torch.where(mask,b.flip(2),b)
        gamma = torch.where(dark<.5,1.2+1.2*u,1.)[:,None,None,None] if light else 1.
        opt.zero_grad(set_to_none=True)
        logits = forward(net,a,gamma)
        loss = torch.nn.functional.cross_entropy(logits,b.long(),ignore_index=255)
        loss.backward()
        opt.step()
        losses.append(loss.detach()*len(idx))
    value = (sum(losses)/len(images)).item()
    assert np.isfinite(value)
    return value


def save(payload,path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def run(group,train,val):
    folder = root/group
    folder.mkdir(parents=True,exist_ok=True)
    cfg = dict(group=group,seed=seed,epochs=epochs,batch=batch,lr=.0003,weight_decay=.0001,
               cbam=group not in ("A0","A1"),light=group not in ("A0","A2"),
               size=[288,384],flip=.5,gamma=[1.2,2.4],light_probability=.5,
               manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),tf32=True)
    if group in ('A4','A5','A6'):
        cfg['fusion']=group
        cfg['fusion_sha']=hashlib.sha256(Path('src/fusion.py').read_bytes()).hexdigest()
    torch.manual_seed(seed)
    net = UNet(cfg["cbam"],fusion=cfg.get("fusion")).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    history = []
    latest = folder/"latest.pt"
    if latest.exists():
        state = torch.load(latest,map_location="cpu",weights_only=True)
        assert state["config"]==cfg
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    (folder/"config.json").write_text(json.dumps(cfg,indent=2))
    for epoch in range(len(history)+1,epochs+1):
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        loss = train_epoch(net,opt,train,epoch,cfg["light"])
        mid = clock()
        scores,_ = evaluate(net,val,[1,2])
        score = sum(m["miou"] for m in scores.values())/2
        record = dict(epoch=epoch,loss=loss,score=score,train_s=mid-start,val_s=clock()-mid,
                      peak_MiB=peak(),scores=scores)
        if score>max((e["score"] for e in history),default=-1):
            save(dict(config=cfg,epoch=epoch,model=net.state_dict()),folder/"best.pt")
        history.append(record)
        save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),history=history),latest)
        (folder/"history.json").write_text(json.dumps(history))
        print(group,epoch,round(loss,4),*[round(s["miou"],5) for s in scores.values()],round(clock()-start,2),flush=True)
    # Recompute validation from disk before permitting held-out evaluation.
    net,best = restore(group)
    scores,_ = evaluate(net,val,[1,2])
    assert scores==history[best-1]["scores"]
    assert best==max(history,key=lambda e:e["score"])["epoch"]
    (folder/"verified.json").write_text(json.dumps(history[best-1],indent=2))


def restore(group, device="cuda", checkpoint=None):
    state = torch.load(checkpoint or root/group/"best.pt",map_location="cpu",weights_only=True)
    net = UNet(state["config"]["cbam"],pretrained=False,fusion=state["config"].get("fusion"))
    net.load_state_dict(state["model"])
    return net.to(device).to(memory_format=torch.channels_last).eval(),state["epoch"]


def test():
    assert all((root/g/"verified.json").exists() for g in groups)
    data = dataset("test")
    for g in groups:
        net,epoch = restore(g)
        scores,preds = evaluate(net,data,[1,1.5,2,2.5])
        (root/g/"test.json").write_text(json.dumps(scores,indent=2))
        print(g,epoch,[v["miou"] for v in scores.values()],flush=True)
        if g in ("A0","A3"):
            np.save(root/g/"dark.npy",preds[2])


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mean,std = [torch.tensor(v,device="cuda") for v in
                ([.485,.456,.406],[.229,.224,.225])]
    if sys.argv[1]=="train":
        train,val = dataset("train"),dataset("val")
        for group in groups:
            run(group,train,val)
    elif sys.argv[1]=="test":
        test()
    else:
        raise ValueError("Expected train or test")
