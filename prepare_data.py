import argparse, csv, json
from pathlib import Path
import numpy as np

def load_dataset(name, root, download=False):
    from torchvision import datasets, transforms
    cls = datasets.MNIST if name == 'MNIST' else datasets.CIFAR10
    return tuple(cls(root=str(root), train=train, transform=transforms.ToTensor(), download=download) for train in (True, False))

def partition(labels, n, alpha, seed):
    labels = np.asarray(labels); rng = np.random.default_rng(seed)
    if len(labels) < n or alpha <= 0: raise ValueError('Invalid partition settings')
    for _ in range(1000):
        groups = [[] for _ in range(n)]
        for c in np.unique(labels):
            idx = rng.permutation(np.flatnonzero(labels == c))
            counts = rng.multinomial(len(idx), rng.dirichlet(np.full(n, alpha)))
            for i, part in enumerate(np.split(idx, np.cumsum(counts)[:-1])): groups[i].extend(part.tolist())
        if min(map(len, groups)) > 0:
            return [rng.permutation(g).tolist() for g in groups]
    raise RuntimeError('Could not obtain nonempty client partitions')

def profiles(n, seed):
    rng = np.random.default_rng(seed)
    corr = np.array([[1,.6,.4,.2],[.6,1,.5,.2],[.4,.5,1,.1],[.2,.2,.1,1]])
    z = rng.multivariate_normal(np.zeros(4), corr, n)
    values = np.clip(np.array([2.5,8,128,.75])+z*np.array([.5,2,32,.15]), [.5,1,16,.1], [5,32,512,1])
    return np.column_stack((values, rng.choice([.1,.25,1.], n)))

def resource_trace(n, rounds, seed, prob=.05):
    rng = np.random.default_rng(seed)
    return rng.uniform(.65,1.,(rounds,n)).astype('float32'), (rng.random((rounds,n))<prob)

def prepare(root, n, alpha, seed, rounds, names):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    for name in names:
        train, test = load_dataset(name, root, True)
        groups = partition(train.targets, n, alpha, seed)
        out = root/'partitions'; out.mkdir(exist_ok=True)
        (out/f'{name}_n{n}_a{alpha}_s{seed}.json').write_text(json.dumps(groups))
        print(name, len(train), len(test), 'partition sizes:', min(map(len,groups)), max(map(len,groups)))
    p = profiles(n, seed)
    np.savetxt(root/'device_profiles.csv', np.column_stack((np.arange(n),p)), delimiter=',', header='client_id,cpu_ghz,ram_gb,disk_gb,battery_fraction,speed_coefficient',comments='',fmt=['%d']+['%.8f']*5)
    availability, stragglers = resource_trace(n,rounds,seed+1)
    np.savez_compressed(root/'resource_trace.npz',availability=availability,stragglers=stragglers)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='data'); p.add_argument('--clients',type=int,default=100); p.add_argument('--alpha',type=float,default=.5); p.add_argument('--seed',type=int,default=42); p.add_argument('--rounds',type=int,default=5000); p.add_argument('--datasets',nargs='+',choices=['MNIST','CIFAR10'],default=['MNIST','CIFAR10']); a=p.parse_args(); prepare(a.root,a.clients,a.alpha,a.seed,a.rounds,a.datasets)
