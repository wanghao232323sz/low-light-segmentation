"""Independent consistency checks of the expanded evaluation."""
import json
from pathlib import Path
import numpy as np

out = Path('runs/expanded')
count = 0
def check(r, n):
    global count
    m = np.asarray(r['matrix'])
    assert m.shape == ((5,5) if n == 4 else (11,11))
    assert (m >= 0).all()
    t = m.diagonal()
    iou = (t/(m.sum(0)+m.sum(1)-t))[:n]
    np.testing.assert_allclose(iou, r['iou'])
    np.testing.assert_allclose(iou.mean(), r['miou'])
    count += 1
    return m.sum(1)

references = {}
for seed in (42,43,44):
    for i in range(7):
        g = f'A{i}'
        r = json.loads((out/f'{seed}_{g}.json').read_text())
        assert (seed,g)==(r['seed'],r['group'])
        d = Path('runs/formal' if seed==42 else f'runs/seed{seed}')/g
        assert all((d/name).stat().st_size>0 for name in ('best.pt','latest.pt','verified.json'))
        cfg = json.loads((d/'config.json').read_text())
        assert cfg['group']==g and cfg['seed']==seed
        history = json.loads((d/'history.json').read_text())
        assert len(history)==15 and r['epoch']==max(history,key=lambda h:h['score'])['epoch']
        for key in ('cam11','cam4'):
            assert set(r[key])=={'1','1.5','2','2.5'}
            for v in r[key].values():
                y = check(v,11 if key=='cam11' else 4)
                np.testing.assert_array_equal(y,references.setdefault(key,y))
        assert set(r['transfer'])==({'normal','off','uniform','shuffle'} if i==6 else {'normal'})
        for mode,data in r['transfer'].items():
            assert set(data)=={'low','BDD','DZ'}
            for key,v in data.items():
                y = check(v,4)
                np.testing.assert_array_equal(y,references.setdefault(key,y))
print('PASS: 21 training histories, 42 checkpoints present,',count,'confusion matrices, IoUs and ground-truth counts.')
