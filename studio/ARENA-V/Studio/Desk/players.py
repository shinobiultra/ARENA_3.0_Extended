"""Small slices of the complete held game for the offline viewer."""
from pathlib import Path
import numpy as np

def games():
    with np.load(Path(__file__).resolve().parents[1]/'Coalitions/hold.npz',allow_pickle=False) as t:
        x=t['scores'].astype(float);labels=t['label'];names=t['id']
        assert x.shape==(148,2,8192,2)
        assert tuple(np.bincount(labels))==(48,100)
        # Exact within-panel weights. Each breed contributes four photos.
        full=(x[labels==0].mean(0)+x[labels==1].mean(0))/2
        out=[dict(title='All 148 photos · balanced',v=full.transpose(0,2,1).round(10).tolist())]
        for image in ('Ragdoll_107','Maine_Coon_121','pomeranian_106'):
            i,=np.flatnonzero(names==image)
            out.append(dict(title=image.replace('_',' '),v=x[i].transpose(0,2,1).round(10).tolist()))
        return out
