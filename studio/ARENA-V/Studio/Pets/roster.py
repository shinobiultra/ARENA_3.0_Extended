"""Prepare the fixed inference roster. The public image archive stays local."""
import argparse, csv, hashlib, re, tarfile
from pathlib import Path
from collections import Counter

DIGESTS = dict(annotations='52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91',
               images='67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d')
SALT = 'arena-v5-20261229'
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def order(key):return hashlib.sha256((SALT+'|'+key).encode()).hexdigest()
def prepare(root):
    for stem,h in DIGESTS.items():
        if digest(root/(stem+'.tar.gz'))!=h:raise ValueError(f'Check {stem} archive')
    with tarfile.open(root/'annotations.tar.gz') as a:
        def read(name):
            return [r.decode().split() for r in a.extractfile('annotations/'+name+'.txt')]
        train=read('trainval'); test=read('test')
    assert len(test)==3669 and len(train)==3680
    assert len({r[0] for r in train+test})==7349
    counts=Counter()
    rows={}
    for split,data in [('smoke',train),('test',test)]:
        for key,b,s,_ in sorted(data,key=lambda r:order(r[0])):
            if not re.fullmatch('[a-zA-Z0-9_]+',key): raise ValueError(key)
            rank=counts[split,b]
            counts[split,b]+=1
            if split=='smoke' and key not in (min((r[0] for r in train if r[2]==s),key=order),): continue
            assert int(s)==(1 if key[0].isupper() else 2)
            panel=split if split=='smoke' else ('primary' if rank<16 else 'extension')
            rows[key]=dict(id=key,breed=int(b),label=int(s)-1,rank=rank,panel=panel)
    out=root/'pets'
    out.mkdir(exist_ok=True)
    with tarfile.open(root/'images.tar.gz','r|gz') as a:
        for f in a:
            key=Path(f.name).stem
            if f.name!=f'images/{key}.jpg' or not f.isfile() or key not in rows: continue
            assert 'sha256' not in rows[key]
            x=a.extractfile(f).read()
            (out/(key+'.jpg')).write_bytes(x)
            rows[key]['sha256']=hashlib.sha256(x).hexdigest()
    assert len(rows)==3671 and all(v.get('sha256') for v in rows.values())
    with open(root/'pets.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))))
        writer.writeheader();writer.writerows(rows.values())
    print(Counter(r['panel'] for r in rows.values()))
    print('Repeated files by SHA-256',len(rows)-len({v['sha256'] for v in rows.values()}))
def select(root,panel):
    with open(root/'pets.csv',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    out=[r for r in rows if r['panel']==panel]
    assert len(out)==len({r['id'] for r in out})==dict(smoke=2,primary=592,extension=3077)[panel]
    for r in out:
        for k in ('label','rank','breed'): r[k]=int(r[k])
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    prepare(p.parse_args().root)
