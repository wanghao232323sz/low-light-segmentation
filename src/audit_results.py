"""Recalculate the primary outcome from published confusion matrices. No GPU required."""
import json
from pathlib import Path
from statistics import mean, stdev

scores = {}
for group in ['A3','PairCE','A8','A9']:
    scores[group] = []
    for seed in (42,43,44):
        record = json.loads(Path(f'results/paired/{seed}_{group}.json').read_text())
        assert (record['group'],record['seed']) == (group,seed)
        m = record['fresh_low']['matrix']
        def iou(i):
            return m[i][i] / (sum(m[i]) + sum(r[i] for r in m) - m[i][i])
        score = mean(iou(i) for i in range(4))
        assert abs(score-record['fresh_low']['miou']) < 1e-10
        scores[group].append(100*score)
    print(f"{group:7} Dim-60 mean {mean(scores[group]):.2f}%")
for baseline,expected in [('A8',1.29), ('PairCE',1.45)]:
    diffs = [a-b for a,b in zip(scores['A9'],scores[baseline])]
    assert round(mean(diffs),2) == expected
    print(f'A9 - {baseline}: {mean(diffs):+.2f} pp, SD {stdev(diffs):.2f} pp')
