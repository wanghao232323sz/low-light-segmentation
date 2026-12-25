import csv, hashlib, json, random, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

tree = json.loads(Path('configs/camvid_tree.json').read_text())
sha = tree['sha']
files = {e['path']:e['sha'] for e in tree['tree']}

def fetch(key):
    dest = Path('data/raw') / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    def valid():
        if not dest.exists():
            return False
        b = dest.read_bytes()
        return hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest() == files[key]
    for ref in [sha, 'master']*4:
        if valid():
            return dest
        subprocess.run(['curl','--max-time','25','-fsSL',f'https://raw.githubusercontent.com/alexgkendall/SegNet-Tutorial/{ref}/{key}','-o',str(dest)])
    if not valid():
        raise IOError(key)
    return dest

if __name__ == '__main__':
    rng = random.Random(42)
    rows = []
    for split,n in [('train',32),('val',8)]:
        lines = fetch('CamVid/'+split+'.txt').read_text().splitlines()
        print(split,len(lines),flush=True)
        for line in rng.sample(lines,n):
            a,b = [s.split('/SegNet/')[-1] for s in line.split()]
            assert Path(a).name == Path(b).name and b==a.replace(split+'/',split+'annot/')
            rows.append([split,'data/raw/'+a,'data/raw/'+b,'SegNet-Tutorial@'+sha,Path(a).stem.split('_')[0]])
    with open('splits/pairs.csv','w',newline='') as f:
        csv.writer(f).writerows([['split','image','mask','source','sequence']]+rows)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch,['Scripts/camvid11.png','Scripts/compute_test_results.m']+[p[9:] for r in rows for p in r[1:3]]))
