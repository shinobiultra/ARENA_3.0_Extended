"""Reproduce the two disjoint classroom rosters from the original archives."""
from pathlib import Path
import csv,tarfile,sys,re,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Pets'))
from roster import order,digest,DIGESTS,select

def allocate(root,out):
    for stem,h in DIGESTS.items():
        if digest(root/(stem+'.tar.gz'))!=h:raise ValueError('input tarball mismatch')
    old=[r for p in ('smoke','primary','extension') for r in select(root,p)]
    ids={r['id'] for r in old}
    sha={r['sha256'] for r in old}
    with tarfile.open(root/'annotations.tar.gz') as a:
        train=[l.decode().split() for l in a.extractfile('annotations/trainval.txt')]
    assert len(train)==3680 and len({r[0] for r in train}&ids)==2
    new={}
    for b in range(1,38):
        eligible=[r for r in train if int(r[1])==b and r[0] not in ids]
        for j,(k,g,s,_) in enumerate(sorted(eligible,key=lambda a:order(a[0]))[:6]):
            assert k not in new and re.fullmatch('[a-zA-Z0-9_]+',k)
            y=int(s)-1
            assert y==(0 if k[0].isupper() else 1)
            new[k]=dict(id=k,breed=b,label=y,rank=j,panel='fit' if j<2 else 'hold')
    assert len(new)==222 and len({r['breed'] for r in new.values() if r['label']==0})==12
    (out/'pets').mkdir(exist_ok=True,parents=True)
    with tarfile.open(root/'images.tar.gz','r|gz') as a:
        for f in a:
            k=Path(f.name).stem
            if f.name!=f'images/{k}.jpg' or not f.isfile() or k not in new:continue
            data=a.extractfile(f).read()
            d=hashlib.sha256(data).hexdigest()
            if d in sha or 'sha256' in new[k]: raise ValueError('duplicate')
            sha.add(d)
            new[k]['sha256']=d
            (out/'pets'/(k+'.jpg')).write_bytes(data)
    assert all(r.get('sha256') for r in new.values())
    with (out/'assigned.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(new.values()))),lineterminator='\n')
        writer.writeheader();writer.writerows(new.values())
    print('Allocated',len(new),digest(out/'assigned.csv'))

if __name__=='__main__':
    allocate(*[Path(p) for p in sys.argv[1:]])
