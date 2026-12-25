"""A disjoint 240-image holdout for the paired consistency study."""
from bdd import prepare,base,fetch
from PIL import Image
import csv,json,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

with open('splits/bdd.csv') as file:
    old=list(csv.DictReader(file))
exclude={r['id'] for r in old}
val=[json.loads(s) for s in (base/'val.jsonl').read_text().splitlines()]
unused=sorted([r for r in val if r['id'] not in exclude],key=lambda r:r['id'])
assert len(unused)==760
rng=random.Random(92026)
chosen=rng.sample(unused,240)
extra=[r for r in unused if r not in chosen]
rng.shuffle(extra)
def check(row):
    for k,suffix in [('file_name','.jpg'),('mask_file_name','.png')]:
        p=fetch(row[k],row['id']+suffix)
        if Image.open(p).size!=(1280,720):
            print('Excluded nonstandard geometry',p,flush=True)
            return None
    return prepare(row)
with ThreadPoolExecutor(5) as pool:
    valid=[r for r in pool.map(check,chosen) if r is not None]
    while len(valid)<240:
        row=check(extra.pop())
        if row: valid.append(row)
    rows=sorted(valid,key=lambda r:(r[1],r[0]))
assert len({r[2] for r in rows}|{r['image_sha'] for r in old})==480
path=Path('splits/bdd_holdout.csv')
if path.exists():
    with path.open() as file:
        assert [(r['id'],r['image_sha'],r['mask_sha']) for r in csv.DictReader(file)]==[(r[0],r[2],r[3]) for r in rows]
else:
    with path.open('w',newline='') as file:
        csv.writer(file).writerows([['id','mean_luma','image_sha','mask_sha','subset']]+
            [r+['low' if i<60 else 'rest'] for i,r in enumerate(rows)])
print('Unique 240+240. New 60th luma:',rows[59][1])
