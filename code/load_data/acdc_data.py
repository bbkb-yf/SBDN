"""Validate the fixed ACDC split and read labeled HDF5 slices."""
import hashlib
from pathlib import Path

import h5py
import numpy as np

from utils.run_state import write


def data_audit(data, out, *, labeled_patients, labeled_slices):
    data=Path(data)
    files={n:[x for x in (data/n).read_text().splitlines() if x] for n in ('train_slices.list','train.list','val.list','test.list')}
    patients=lambda xs:{x.split('_')[0] for x in xs}
    labeled=files['train_slices.list'][:labeled_slices];lp=patients(labeled)
    assert len(lp)==labeled_patients and len(labeled)==labeled_slices
    assert [x for x in files['train_slices.list'] if x.split('_')[0] in lp]==labeled,'Partial patient labeling'
    tr,va,te=[patients(files[n]) for n in ('train_slices.list','val.list','test.list')]
    assert not(tr&va or tr&te or va&te) and lp<=tr
    assert len(files['train_slices.list'])==1312 and len(files['val.list'])==20 and len(files['test.list'])==40
    for c in labeled:
        with h5py.File(data/'data/slices'/(c+'.h5'),'r') as f:
            assert f['image'].shape==f['label'].shape and np.isfinite(f['image'][:]).all()
    result=dict(status='PASSED',protocol='ACDC fixed patient split',labeled_patients=labeled_patients,labeled_slices=labeled_slices,
        patient_disjoint=True,complete_labeled_patient=True,counts={k:len(v) for k,v in files.items()},
        list_sha256={n:hashlib.sha256((data/n).read_bytes()).hexdigest() for n in files})
    write(out,result);return labeled

def read_hdf5_slice(case, data):
    with h5py.File(Path(data) / 'data' / 'slices' / f'{case}.h5', 'r') as sample:
        return sample['image'][:], sample['label'][:]
