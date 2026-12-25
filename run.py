"""Run from the repository root. See README.md for setup and input formats."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


def call(script, *args):
    print('Running', script, *args, flush=True)
    subprocess.run([sys.executable, '-B', 'src/' + script + '.py', *args], check=True)


def download(url, dst, expected):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.part') if not dst.exists() else dst
    if not dst.exists():
        subprocess.run(['curl', '-fSL', '--retry', '3', url, '-o', str(tmp)], check=True)
    with tmp.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise SystemExit(f'Unexpected SHA256: {tmp}')
    if tmp != dst:
        tmp.replace(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['test', 'sample', 'prepare', 'train', 'external', 'evaluate', 'demo'])
    parser.add_argument('image', nargs='?', type=Path)
    args = parser.parse_args()
    if args.image and args.task != 'demo':
        parser.error('Only demo accepts an image')
    sys.path.insert(0, str(ROOT / 'src'))
    if args.task == 'test':
        call('test_paired')
        call('check_fusion')
        call('audit_results')
    elif args.task in ('sample', 'demo'):
        image = args.image
        if not image:
            from fetch import fetch
            image = fetch('CamVid/val/0016E5_07959.png')
            print('Sample:', image)
        if args.task == 'demo':
            call('predict', str(image), '--group', 'A9')
    elif args.task == 'prepare':
        download('https://download.pytorch.org/models/resnet18-f37072fd.pth', 'data/resnet18.pth',
                 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec')
        call('full')
        call('check')
    elif args.task == 'external':
        download('https://data.vision.ee.ethz.ch/csakarid/shared/GCMA_UIoU/Dark_Zurich_val_anon.zip',
                 'data/night/dz.zip', 'f9cf83dbafb2841d74b2805e42f3aa2c4d61ed8fb811af7a890fbee7da0c0733')
        call('bdd')
        call('bdd_holdout')
    else:
        import torch
        if not torch.cuda.is_available():
            parser.error('Full training and evaluation require CUDA. Use test, demo or src/compare.py for CPU.')
        if args.task == 'train':
            if not torch.cuda.is_bf16_supported():
                parser.error('The paired training protocol uses BF16.')
            call('formal', 'train')
            call('repeats')
            call('extend')
            call('paired')
        else:
            call('formal', 'test')
            for script in ['night','transfer','summarize','audit_expanded','a7',
                           'report_a7','eval_paired','report_pair']:
                call(script)


if __name__ == '__main__':
    main()
