from pathlib import Path
import csv
import numpy as np

out=Path('runs/a7')
with (out/'scores.csv').open() as f:
    rows=list(csv.DictReader(f))
fields=['A3','fixed','adaptive','flip','A7']
assert len(rows)==21
with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['data','adjusted','n',*fields,'adaptive-A3','A7-A3','A7-flip','adaptive-fixed'])
    for key in dict.fromkeys(r['data'] for r in rows):
        part=[r for r in rows if r['data']==key]
        assert sorted(int(r['seed']) for r in part)==[42,43,44]
        a=np.array([[float(r[k]) for k in fields] for r in part])
        z=np.column_stack([a,a[:,2]-a[:,0],a[:,4]-a[:,0],a[:,4]-a[:,3],a[:,2]-a[:,1]])
        w.writerow([key,part[0]['adjusted'],part[0]['total'],*[round(v,3) for v in z.mean(0)]])
        print(key,'adaptive vs A3',z[:,5].round(2),'adaptive vs fixed',z[:,8].round(2))
