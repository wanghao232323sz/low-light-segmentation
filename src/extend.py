"""Train A4-A6 with the original training loop, datasets and schedule."""
from pathlib import Path
import formal as f
from repeats import init

SEEDS=(42,43,44)
ALL=tuple(f'A{i}' for i in range(7))

def folder(seed):
    return Path("runs/formal" if seed==42 else f"runs/seed{seed}")

if __name__=='__main__':
    init()
    train,val=f.dataset("train"),f.dataset("val")
    for seed in SEEDS:
        f.seed=seed
        f.root=folder(seed)
        for group in ALL[4:]:
            print(seed,group,flush=True)
            f.run(group,train,val)
