"""Dark Zurich validation split, held out for real-night transfer only."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
from PIL import Image
import numpy as np
import torch
from formal import restore, groups
from pilot import confusion, metrics

out = Path('runs/night')
out.mkdir(exist_ok=True, parents=True)
archive = Path('data/night/dz.zip')
source = 'https://data.vision.ee.ethz.ch/csakarid/shared/GCMA_UIoU/Dark_Zurich_val_anon.zip'
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
z = zipfile.ZipFile(archive)
assert z.testzip() is None
images = sorted(p for p in z.namelist() if '/val/night/' in p and p.endswith('_rgb_anon.png'))
assert len(images)==len(set(images))==50
assert len([p for p in z.namelist() if p.endswith('_gt_labelTrainIds.png')])==50
# Keep non-target labels in the confusion matrix to count false positives.
gt_map = np.full(256,4,np.uint8)
gt_map[[0,1,2,10,255]] = [0,1,2,3,255]
pred_map = np.full(11,4,np.uint8)
pred_map[[3,4,1,0]] = [0,1,2,3]
xs,ys,manifest = [],[],[]
for p in images:
    prefix = p.replace('rgb_anon/','gt/').removesuffix('_rgb_anon.png')+'_gt_'
    mask,inv = prefix+'labelTrainIds.png',prefix+'invIds.png'
    x,y,v = [Image.open(io.BytesIO(z.read(k))) for k in [p,mask,inv]]
    assert x.size==y.size==v.size==(1920,1080)
    assert y.mode==v.mode=='L' and v.getextrema()[1]<=1
    assert set(np.unique(y))<=set(range(19))|{255}
    a=np.array(x.convert('RGB').resize((384,216),Image.Resampling.BILINEAR))
    b=gt_map[np.array(y.resize((384,216),Image.Resampling.NEAREST))]
    b[np.array(v.resize((384,216),Image.Resampling.NEAREST))==1]=255
    manifest.append([p,mask,inv,(b==255).mean()])
    xs.append(a)
    ys.append(b)
with open('splits/night.csv','w',newline='') as f:
    csv.writer(f).writerows([['image','mask','invalid','ignored_fraction']]+manifest)
x=torch.tensor(np.stack(xs),device='cuda').float()/255
x=torch.nn.functional.pad(x.permute(0,3,1,2),(0,0,36,36))
mean,std=[torch.tensor(t,device='cuda')[None,:,None,None] for t in
          ([.485,.456,.406],[.229,.224,.225])]
x=((x-mean)/std).contiguous(memory_format=torch.channels_last)
y=np.stack(ys)
scores={}
panels=[np.stack(xs),y]
with torch.inference_mode():
    for g in groups:
        model,epoch=restore(g)
        p=pred_map[torch.cat([model(b).argmax(1)[:,36:252] for b in x.split(4)]).cpu().numpy()]
        mat=confusion(y,p,5)
        assert mat.sum()==(y!=255).sum()
        iou=metrics(mat)['iou'][:4]
        scores[g]=dict(epoch=epoch,matrix=mat.tolist(),iou=iou,miou=sum(iou)/4)
        print(g,epoch,iou,sum(iou)/4)
        if g in ['A0','A3']:
            panels.append(p)
result=dict(source=source,sha256=sha,images=len(y),ignored=(y==255).mean(),
            classes=['road','sidewalk','building','sky','other'],scores=scores)
print('ignored',result['ignored'],sha)
(out/'scores.json').write_text(json.dumps(result,indent=2))
with (out/'results.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['group','epoch','miou4','road','sidewalk','building','sky']]+
        [[g,s['epoch'],s['miou'],*s['iou']] for g,s in scores.items()])
palette=np.array([[151,88,155],[60,90,225],[166,45,42],[110,200,230],[85,85,85],[0,0,0]],np.uint8)
def paint(p):
    return palette[np.where(p==255,5,p)]
Image.fromarray(np.vstack([np.hstack([panels[0][i]]+[paint(p[i]) for p in panels[1:]])
                            for i in [0,16,32,49]])).save(out/'examples.png')
