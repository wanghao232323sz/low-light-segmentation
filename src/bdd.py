"""Freeze a brightness-stratified holdout before inference. No model imports."""
import csv, hashlib, json, random, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

base=Path('data/bdd')
base.mkdir(exist_ok=True, parents=True)
url='https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation/resolve/main/data/'
def fetch(remote,name):
    p=base/name
    if p.exists(): return p
    tmp=p.with_suffix(p.suffix+'.part')
    for i in range(5):
        status=subprocess.run(['curl','-fsSL','--max-time','35',remote if remote.startswith('https://') else url+remote,'-o',str(tmp)])
        if not status.returncode:
            tmp.replace(p)
            return p
        time.sleep(2**i)
    raise IOError(remote)

def prepare(r):
    x=fetch(r['file_name'],r['id']+'.jpg')
    y=fetch(r['mask_file_name'],r['id']+'.png')
    im,mask=Image.open(x),Image.open(y)
    assert im.size==mask.size==(1280,720) and mask.mode in ('L','P')
    assert set(np.unique(mask))<=set(range(19))|{255}
    brightness=float(np.asarray(im.convert('L')).mean()/255)
    return [r['id'],brightness,*[hashlib.sha256(p.read_bytes()).hexdigest() for p in (x,y)]]

if __name__=='__main__':
    fetch('https://raw.githubusercontent.com/bdd100k/bdd100k/master/doc/source/license.rst','LICENSE.rst')
    val=[json.loads(s) for s in fetch('metadata_validation.jsonl','val.jsonl').read_text().splitlines()]
    assert len(val)==len({r['id'] for r in val})==1000
    chosen=random.Random(2026).sample(sorted(val,key=lambda r:r['id']),240)
    with ThreadPoolExecutor(6) as pool:
        rows=sorted(pool.map(prepare,chosen),key=lambda r:(r[1],r[0]))
    assert len(set(r[2] for r in rows))==240
    if Path('splits/bdd.csv').exists():
        with open('splits/bdd.csv') as old:
            expected=list(csv.DictReader(old))
        assert [(r['id'],r['image_sha'],r['mask_sha']) for r in expected]==[(r[0],r[2],r[3]) for r in rows], 'Archive changed; retaining frozen manifest'
    with open('splits/bdd.csv','w',newline='') as f:
        csv.writer(f).writerows([['id','mean_luma','image_sha','mask_sha','subset']]+
            [r+['low' if i<60 else 'rest'] for i,r in enumerate(rows)])
    print('low, cutoff, max',rows[0][1],rows[59][1],rows[-1][1])
