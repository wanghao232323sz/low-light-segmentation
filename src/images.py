import csv
from pathlib import Path
import numpy as np
from PIL import Image

out = Path('runs/pilot')
names = 'Sky Building Pole Road Pavement Tree SignSymbol Fence Car Pedestrian Bicyclist Unlabelled'.split()
with Path('configs/classes.csv').open(encoding='utf-8-sig') as file:
    colors = np.array([[int(row[c]) for c in 'RGB'] for row in csv.DictReader(file)], dtype=np.uint8)
rows = list(csv.DictReader(open('splits/pairs.csv')))
size = (384,288)

def read(row):
    im = Image.open(row['image']).convert('RGB')
    mask = Image.open(row['mask'])
    assert im.size == mask.size and mask.mode == 'L' and mask.getextrema()[1] <= 11
    scale = min(w/h for w,h in zip(size,im.size))
    new = tuple(round(x*scale) for x in im.size)
    offset = tuple((x-y)//2 for x,y in zip(size,new))
    x,y = Image.new('RGB',size),Image.new('L',size,255)
    x.paste(im.resize(new,Image.Resampling.BILINEAR),offset)
    y.paste(mask.resize(new,Image.Resampling.NEAREST),offset)
    y = np.array(y)
    y[y==11] = 255
    return np.asarray(x),y

def panel(path,images,labels,*preds):
    canvas = Image.new('RGB',(size[0]*(2+max(1,len(preds))),size[1]*len(images)))
    def paint(a):
        return Image.fromarray(colors[np.where(a==255,11,a)])
    for i,(x,y) in enumerate(zip(images,labels)):
        photo,gt = Image.fromarray(x),paint(y)
        cells = [photo,gt]+([paint(p[i]) for p in preds] or [Image.blend(photo,gt,.45)])
        for j,c in enumerate(cells):
            canvas.paste(c,(j*size[0],i*size[1]))
    canvas.save(out/path)

if __name__=='__main__':
    import hashlib
    assert len(rows)==40 and len({Path(r['image']).stem for r in rows})==40
    assert len({hashlib.sha256(Path(r['image']).read_bytes()).digest() for r in rows})==40
    x,y = map(np.stack,zip(*(read(r) for r in rows)))
    with open('configs/classes.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['raw','name','train','R','G','B','ignore'])
        for i,n in enumerate(names):
            w.writerow([i,n,i if i<11 else 255,*colors[i],i==11])
    for s in ['train','val']:
        a=y[[r['split']==s for r in rows]]
        print(s,a.shape,np.unique(a,return_counts=True))
    ids=[0,1,2,3,32,33]
    panel('overlay.png',x[ids],y[ids])
    Image.open(out/'overlay.png').resize((576,864)).save(out/'preview.png')
