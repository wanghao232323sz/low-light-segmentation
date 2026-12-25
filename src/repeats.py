"""Repeat the original four controls without modifying seed 42."""
from pathlib import Path
import torch
import formal as f

def init():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    f.mean,f.std = [torch.tensor(t,device='cuda') for t in
                    ([.485,.456,.406],[.229,.224,.225])]

if __name__ == '__main__':
    init()
    train,val=f.dataset("train"),f.dataset("val")
    for seed in (43,44):
        f.seed=seed
        f.root=Path(f"runs/seed{seed}")
        for group in f.groups:
            print(seed,group,flush=True)
            f.run(group,train,val)
