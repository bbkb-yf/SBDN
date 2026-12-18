"""Write run metadata and capture or restore the training RNG state."""
import json
from pathlib import Path
import random

import numpy as np
import torch


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)

def append(path,value):
    with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(value)+'\n')

def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def restore(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])
