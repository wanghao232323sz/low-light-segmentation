import csv
import json
import sys
import time
import numpy as np
import torch
from images import out, read, rows, panel
from model import UNet


def confusion(y,p,c=11):
    keep = y!=255
    return np.bincount(y[keep].astype(int)*c+p[keep],minlength=c*c).reshape(c,c)


def metrics(m):
    tp = np.diag(m)
    union = m.sum(0)+m.sum(1)-tp
    iou = [float(t/u) if u else None for t,u in zip(tp,union)]
    return dict(miou=float(np.mean([v for v in iou if v is not None])),
                accuracy=float(tp.sum()/m.sum()),iou=iou,matrix=m.tolist())


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def setup(attention=False):
    torch.manual_seed(42)
    net = UNet(attention).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
    torch.cuda.reset_peak_memory_stats()
    return net,opt


def step(net,opt,idx):
    net.train()
    opt.zero_grad(set_to_none=True)
    z = net(normalize(x[idx]))
    loss = torch.nn.functional.cross_entropy(z,y[idx],ignore_index=255)
    loss.backward()
    opt.step()
    return loss.item()


def normalize(a):
    return (a-mean)/std


@torch.no_grad()
def predict(net,a,gamma=1):
    net.eval()
    return torch.cat([net(normalize(b**gamma)).argmax(1) for b in a.split(4)]).cpu().numpy()


def validate(net):
    results = {}
    for g in (1,2):
        pred = predict(net,x[32:],g)
        results[str(g)] = metrics(confusion(labels[32:],pred))
    return results


def peak():
    return round(torch.cuda.max_memory_allocated()/2**20,1)


def fixed():
    net,opt = setup()
    before = predict(net,x[:4])
    with torch.no_grad():
        print(x[:4].shape,y[:4].shape,net(normalize(x[:4])).shape,np.unique(labels[:4],return_counts=True))
    losses = []
    with open(out/'loss.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step','loss'])
        for i in range(1,151):
            loss = step(net,opt,slice(4))
            assert np.isfinite(loss)
            losses.append(loss)
            writer.writerow([i,loss])
            if i%10==0:
                print(i,loss)
                f.flush()
    after = predict(net,x[:4])
    panel('fixed.png',photos[:4],labels[:4],before,after)
    return dict(first10=np.mean(losses[:10]),last10=np.mean(losses[-10]),
                peak_MiB=peak(),fit_miou=metrics(confusion(labels[:4],after))['miou'])


def train():
    net,opt = setup()
    history = []
    best = -1
    for epoch in range(1,4):
        start = clock()
        losses = [step(net,opt,i) for i in torch.randperm(32).split(4)]
        mid = clock()
        scores = validate(net)
        end = clock()
        score = np.mean([s['miou'] for s in scores.values()])
        print(epoch,np.mean(losses),score,mid-start,end-mid,peak())
        history.append(dict(epoch=epoch,loss=np.mean(losses),train_s=mid-start,
                            val_s=end-mid,peak_MiB=peak(),score=score,scores=scores))
        if score>best:
            best = score
            torch.save(dict(model=net.state_dict(),epoch=epoch),out/'best.pt')
    return history


def benchmark(attention):
    net,opt = setup(attention)
    for _ in range(3):
        step(net,opt,slice(4))
    start = clock()
    for i in range(16):
        step(net,opt,slice(4))
    mid = clock()
    validate(net)
    end = clock()
    if attention:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.attention.parameters())
    return dict(batch_s=(mid-start)/16,val8_s=end-mid,peak_MiB=peak(),
                params=sum(p.numel() for p in net.parameters()))


def reload_best():
    net = UNet(pretrained=False).cuda()
    ck = torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck['model'])
    scores = validate(net)
    orig = json.loads((out/'results.json').read_text())['epochs'][ck['epoch']-1]
    (out/'reload.json').write_text(json.dumps(scores,indent=2))
    print(ck['epoch'],scores['1']['miou'],scores['2']['miou'])
    assert scores == orig['scores']
    for g in scores:
        np.savetxt(out/f'confusion_{g}.csv',scores[g]['matrix'],fmt='%d',delimiter=',')
    panel('validation.png',photos[32:],labels[32:],predict(net,x[32:]),predict(net,x[32:],2))
    print('Identical confusion matrices')


if __name__=='__main__':
    check = metrics(confusion(np.array([0,0,1,255]),np.array([0,1,1,0]),2))
    assert check['iou']==[.5,.5] and check['accuracy']==2/3
    assert [r['split'] for r in rows]==['train']*32+['val']*8
    photos,labels = map(np.stack,zip(*(read(r) for r in rows)))
    x = torch.tensor(photos,device='cuda').permute(0,3,1,2).float()/255
    y = torch.tensor(labels,device='cuda').long()
    mean,std = [torch.tensor(v,device='cuda')[None,:,None,None] for v in
                ([.485,.456,.406],[.229,.224,.225])]
    if sys.argv[1]=='train':
        results = dict(fixed=fixed(),epochs=train(),baseline=benchmark(False),cbam=benchmark(True))
        (out/'results.json').write_text(json.dumps(results,indent=2))
    elif sys.argv[1]=='reload':
        reload_best()
    else:
        raise ValueError('Expected train or reload')
