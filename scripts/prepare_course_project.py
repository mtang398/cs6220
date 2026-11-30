"""Recreate only missing prepared datasets used by the course study."""
import sys
from pathlib import Path
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nystrom_project.datasets import acquire,prepare

if __name__=='__main__':
    if any(not (ROOT/'data'/f'{name}.npz').exists() for name in ['concrete','airfoil']):acquire(ROOT)
    cases=[('synthetic',target,.001,2560) for target in ['smooth','random','mixed']]
    cases += [(name,'observed',1e-5,640) for name in ['concrete','airfoil']]
    with threadpool_limits(limits=1):
        for dataset,target,lam,n in cases:
            size=f'-n{n}' if dataset=='synthetic' else ''
            path=ROOT/'data/prepared'/f'{dataset}{size}-{target}-s0-lambda{lam:g}.npz'
            if not path.exists():
                path,_=prepare(ROOT,dataset,0,lam,target,n)
            print(path.relative_to(ROOT))
