"""Evaluate the three seed-42 checkpoints on the fixed BDD100K Dim-60 split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from bdd import base, fetch
from formal import restore
from transfer import GT, PRED, common


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_pair(row):
    arrays = []
    for ext, key, method in [('jpg', 'image_sha', Image.Resampling.BILINEAR),
                             ('png', 'mask_sha', Image.Resampling.NEAREST)]:
        file = base / (row['id'] + '.' + ext)
        if digest(file) != row[key]:
            raise ValueError(f'File differs from the frozen split: {file}')
        with Image.open(file) as im:
            if ext == 'jpg':
                im = im.convert('RGB')
            arrays.append(np.asarray(im.resize((384, 216), method)))
    return arrays


@torch.inference_mode()
def evaluate(device, download):
    with open('splits/bdd_holdout.csv') as f:
        rows = [r for r in csv.DictReader(f) if r['subset'] == 'low']
    assert len(rows) == 60
    hashes = json.loads(Path('configs/weights.json').read_text())
    for name, expected in hashes.items():
        file = Path('weights') / name
        if not file.is_file() or digest(file) != expected:
            raise SystemExit(f'Missing or incorrect {file}. Use the team package.')
    if download:
        meta = fetch('metadata_validation.jsonl', 'val.jsonl')
        by_id = {r['id']: r for r in map(json.loads, meta.read_text().splitlines())}
        def get(row):
            entry = by_id[row['id']]
            fetch(entry['file_name'], row['id'] + '.jpg')
            fetch(entry['mask_file_name'], row['id'] + '.png')
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(get, rows))
    pairs = list(map(read_pair, rows))
    x, y = [np.stack(z) for z in zip(*pairs)]
    mean = torch.tensor([.485, .456, .406], device=device)
    std = torch.tensor([.229, .224, .225], device=device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    results = {}
    for group in ['PairCE', 'A8', 'A9']:
        model, epoch = restore(group, device, Path('weights') / f'{group}_seed42.pt')
        predictions = []
        for batch in torch.from_numpy(x).split(4):
            raw = batch.to(device).float().div(255)
            padded = torch.nn.functional.pad(raw.permute(0,3,1,2), (0,0,36,36))
            inp = ((padded - mean[None,:,None,None]) / std[None,:,None,None])
            logits = model(inp.contiguous(memory_format=torch.channels_last))
            predictions.append(logits.argmax(1)[:,36:252].cpu().numpy())
        score = common(GT[y], PRED[np.concatenate(predictions)])
        ref = json.loads(Path(f'results/paired/42_{group}.json').read_text())['fresh_low']
        print(f"{group} epoch {epoch}   mIoU {100*score['miou']:.4f}%   reference {100*ref['miou']:.4f}%", flush=True)
        results[group] = score
    out = Path('runs') / f'dim60_seed42_{device}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print('Saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--download', action='store_true', help='Fetch the 60 images and labels from the BDD100K mirror')
    args = parser.parse_args()
    evaluate(args.device, args.download)
