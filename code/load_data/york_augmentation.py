"""Independent source-only sampling and paired FFT replacement; no extra model calls."""
import hashlib, itertools, json
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.ndimage import zoom
from load_data import TwoStreamBatchSampler
from load_data.dataset import iterate_once, iterate_eternally, grouper

_rng=None
_configured_seed=42

def configure(seed=42):
    global _rng, _configured_seed
    _configured_seed=int(seed)
    _rng=np.random.default_rng(82000+seed)

def append(path,row):
    with Path(path).open('a') as f:f.write(json.dumps(row)+'\n')

def source_statistics(dataset,indices):
    """Only the explicitly labelled source prefix is opened; no unlabelled or target labels."""
    indices=list(indices);assert indices==list(range(68))
    names=[dataset.sample_list[i] for i in indices]
    patients={n.split('_')[0] for n in names}
    assert patients=={'patient038','patient050','patient099'},patients
    area=[];hashes=[]
    for name in names:
        p=Path(dataset._base_dir)/'data/slices'/f'{name}.h5'
        with h5py.File(p,'r') as f:label=f['label'][:]
        assert label.ndim==2 and set(np.unique(label))<={0,1,2,3}
        label=zoom(label,(256/label.shape[0],256/label.shape[1]),order=0)
        area.append([int((label==c).sum()) for c in (1,2,3)])
        hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
    area=np.asarray(area);small=np.zeros(len(indices),bool);thresholds={}
    for j in range(3):
        positive=area[:,j]>0;assert positive.any()
        q=float(np.quantile(area[positive,j],.25));thresholds[str(j+1)]=q
        small|=positive&(area[:,j]<=q)
    weights=np.where(small,2.,1.)
    return dict(indices=indices,areas=area.tolist(),small_flags=small.tolist(),weights=weights.tolist(),
                thresholds=thresholds,labelled_slices=68,patients=sorted(patients),input_sha256=hashes,
                policy='positive class area lower quartile after nearest resize256; union flag; weight2 versus1')

class SmallTargetSampler(TwoStreamBatchSampler):
    def __init__(self,primary,secondary,batch,secondary_batch,weights,small,folder,seed=42):
        super().__init__(primary,secondary,batch,secondary_batch)
        self.weights=np.asarray(weights,float);self.weights/=self.weights.sum()
        self.small=np.asarray(small,bool);self.rng=np.random.default_rng(72000+seed)
        self.folder=Path(folder);self.batches=0;self.small_draws=0;self.label_draws=0

    def __iter__(self):
        # Preserve baseline global NumPy permutation consumption and epoch length.
        primary_iter=iterate_once(self.primary_indices)
        secondary_iter=iterate_eternally(self.secondary_indices)
        for _,secondary in zip(grouper(primary_iter,self.primary_batch_size),grouper(secondary_iter,self.secondary_batch_size)):
            batch=self.rng.choice(self.primary_indices,self.primary_batch_size,replace=False,p=self.weights)
            assert len(set(batch))==self.primary_batch_size
            self.batches+=1;self.small_draws+=int(self.small[batch].sum());self.label_draws+=len(batch)
            if self.batches==1 or self.batches%100==0:
                append(self.folder/'sampling_counts.jsonl',dict(batch=self.batches,label_draws=self.label_draws,
                    small_draws=self.small_draws,observed_small_fraction=self.small_draws/self.label_draws))
            yield tuple(int(x) for x in batch)+secondary

def make_sampler(dataset,primary,secondary,batch,secondary_batch,mode,folder):
    if mode!='small_target':return TwoStreamBatchSampler(primary,secondary,batch,secondary_batch)
    stats=source_statistics(dataset,primary)
    (Path(folder)/'source_sampling_audit.json').write_text(json.dumps(stats,indent=2))
    return SmallTargetSampler(primary,secondary,batch,secondary_batch,stats['weights'],stats['small_flags'],folder,seed=_configured_seed)

def low_component(x,threshold=30):
    h,w=x.shape[-2:];assert 0<threshold<min(h,w)//2
    mask=x.new_zeros((h,w));mask[h//2-threshold:h//2+threshold,w//2-threshold:w//2+threshold]=1
    f=torch.fft.fftshift(torch.fft.fft2(x,dim=(-2,-1)),dim=(-2,-1))
    return torch.abs(torch.fft.ifft2(torch.fft.ifftshift(f*mask,dim=(-2,-1)),dim=(-2,-1)))

def swap_both(x,y):
    assert x.shape==y.shape and x.ndim==4
    a,b=low_component(x),low_component(y)
    return x-a+b,y-b+a

def replace_pair(x,y,labeled_bs,mode,iteration,folder):
    if mode!='paired_lowfreq':return x,y
    assert _rng is not None and x.shape==y.shape
    # Corresponding post-CutMix views have the same geometry and semantic mask.
    # Only one of the paired views survives the original half-batch split.
    # Apply p=.5 to that consumed view; the other view is its donor only.
    n=x.shape[0]-labeled_bs;assert n%2==0
    selected=_rng.random(n)<.5;direction=(np.arange(n)>=n//2).astype(int)
    selected_x=torch.as_tensor(selected&(direction==0),device=x.device)
    selected_y=torch.as_tensor(selected&(direction==1),device=x.device)
    with torch.no_grad():
        a,b=swap_both(x[labeled_bs:],y[labeled_bs:])
        xx=x.clone();yy=y.clone()
        xx[labeled_bs:]=torch.where(selected_x[:,None,None,None],a,x[labeled_bs:])
        yy[labeled_bs:]=torch.where(selected_y[:,None,None,None],b,y[labeled_bs:])
        assert torch.isfinite(xx).all() and torch.isfinite(yy).all()
        assert torch.equal(xx[:labeled_bs],x[:labeled_bs]) and torch.equal(yy[:labeled_bs],y[:labeled_bs])
    if iteration<2 or (iteration+1)%100==0:
        append(Path(folder)/'lowfreq_counts.jsonl',dict(iteration=iteration+1,pairs=n,selected=int(selected.sum()),
            replaced_view1=int(selected_x.sum()),replaced_view2=int(selected_y.sum()),extra_model_forwards=0,
            view1_rms_change=float((xx-x).square().mean().sqrt()),view2_rms_change=float((yy-y).square().mean().sqrt()),
            minimum=float(torch.minimum(xx.min(),yy.min())),maximum=float(torch.maximum(xx.max(),yy.max()))))
    return xx,yy

def audit_mix(before,after,iteration,folder):
    if iteration>=2 and (iteration+1)%100:return
    counts=[]
    for c in (1,2,3):
        a=(before==c).flatten(1).sum(1);b=(after==c).flatten(1).sum(1)
        counts.append(dict(label=c,nonempty_before=int((a>0).sum()),nonempty_after=int((b>0).sum()),
                           absent_after_despite_present_before=int(((a>0)&(b==0)).sum())))
    append(Path(folder)/'cutmix_coverage.jsonl',dict(iteration=iteration+1,classes=counts,
        note='after legitimate image-label CutMix; not proof of incorrect label erasure'))
