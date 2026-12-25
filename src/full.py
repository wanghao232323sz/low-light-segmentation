from fetch import fetch,sha,files,ThreadPoolExecutor
from pathlib import Path
import numpy as np
import csv,hashlib,json
from PIL import Image

rows=[]
for split,n in [('train',367),('val',101),('test',233)]:
    lines=fetch('CamVid/'+split+'.txt').read_text().splitlines()
    assert len(lines)==n,(split,len(lines))
    for line in lines:
        x,y=[s.split('/SegNet/')[-1] for s in line.split()]
        assert x in files and y==x.replace(split+'/',split+'annot/') and y in files
        rows.append([split,'data/raw/'+x,'data/raw/'+y,Path(x).stem.split('_')[0],sha])
assert len(set(r[1] for r in rows))==701
with ThreadPoolExecutor(14) as pool:
    for i,_ in enumerate(pool.map(fetch,[p[9:] for r in rows for p in r[1:3]])):
        if i%50==0: print(i,flush=True)
seen={}
stats={}
for s,x,y,*_ in rows:
    a,b=Image.open(x),Image.open(y)
    assert a.size==b.size==(480,360) and b.mode=='L' and b.getextrema()[1]<=11
    key=hashlib.sha256(a.convert('RGB').tobytes()).hexdigest()
    if key in seen: print('duplicate',x,seen[key])
    seen[key]=x
    counts=stats.setdefault(s,np.zeros(12,dtype=int))
    counts+=np.bincount(np.array(b).ravel(),minlength=12)
assert len(seen)==701
with open('splits/full.csv','w',newline='') as f:
    csv.writer(f).writerows([['split','image','mask','sequence','commit']]+rows)
with open('splits/stats.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['split','images','valid','ignore','raw_id','pixels','valid_fraction'])
    for s,c in stats.items():
        total=c[:11].sum()
        print(s,total,c[-1])
        for i,n in enumerate(c[:11]):
            w.writerow([s,sum(r[0]==s for r in rows),total,c[-1],i,n,n/total])
