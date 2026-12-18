"""MM A/B NPY source adapter; /255 follows the existing MM reader exactly."""
import hashlib,json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
def lists(root):
 root=Path(root)
 return {n:(root/n).read_text().splitlines() for n in ('AB_train_slices.list','AB_val.list','test_A.list','test_B.list','test_C.list','test_D.list')}
def volume_key(case):
 p=Path(case)
 if '/slices/' in case:
  m,phase,vid,z=p.stem.split('_');assert (m,phase)==p.parts[:2];return m,phase,vid
 return p.parts[0],p.parts[1],p.stem
def read(case,root,train):
 p=Path(root)/(case+'.npy' if train else case)
 relative=p.relative_to(root)
 key, value=('train_image','train_label') if train else ('val_image','val_label')
 label_path=Path(root).joinpath(*(value if part==key else part for part in relative.parts))
 image=np.load(p,allow_pickle=False).astype(np.float32)/255.0
 label=np.load(label_path,allow_pickle=False)
 assert image.shape==label.shape and np.isfinite(image).all()
 assert image.ndim==(2 if train else 3)
 return image,label
def read_slice(case,root):return read(case,root,True)
class BaseDataSets(Dataset):
 def __init__(self,base_dir=None,split='train',num=None,transform=None,**kwargs):
  assert split in ('train','val');self._base_dir=base_dir;self.split=split;self.transform=transform
  self.sample_list=(Path(base_dir)/('AB_train_slices.list' if split=='train' else 'AB_val.list')).read_text().splitlines()
  if num is not None:self.sample_list=self.sample_list[:num]
 def __len__(self):return len(self.sample_list)
 def __getitem__(self,idx):
  image,label=read(self.sample_list[idx],self._base_dir,self.split=='train');sample=dict(image=image,label=label)
  if self.split=='train':sample=self.transform(sample)
  sample['idx']=idx;return sample
def audit(root,out):
 root=Path(root);ls=lists(root);train=ls['AB_train_slices.list'];val=ls['AB_val.list'];test=[x for n,a in ls.items() if n.startswith('test_') for x in a]
 labeled=train[:35];keys={volume_key(x) for x in labeled};assert len(labeled)==35 and len(keys)==4
 assert [x for x in train if volume_key(x) in keys]==labeled,'Partial labeled volume'
 tr,va,te=[{volume_key(x) for x in a} for a in (train,val,test)]
 assert not(tr&va or tr&te or va&te)
 patient=lambda a:{(m,i) for m,p,i in a}
 assert not(patient(tr)&patient(va) or patient(tr)&patient(te) or patient(va)&patient(te))
 assert len(train)==2518 and len(val)==64 and len(test)==102
 for case in labeled:
  a,b=read_slice(case,root);assert set(np.unique(b))<={0,1,2,3}
 result=dict(status='PASSED',protocol='MM A/B source, 4 complete labeled volumes / 35 slices',labeled_volumes=4,labeled_slices=35,complete_labeled_volumes=True,volume_disjoint=True,inferred_patient_disjoint=True,patient_key='vendor+numericID across ED/ES; original patient metadata not independently verified',source_vendors=['A','B'],counts={n:len(v) for n,v in ls.items()},train_volumes=len(tr),train_inferred_patients=len(patient(tr)),list_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ls},normalization='astype float32 then /255, original MM reader',native_labels=[0,1,2,3])
 out=Path(out);tmp=out.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)
 return labeled
