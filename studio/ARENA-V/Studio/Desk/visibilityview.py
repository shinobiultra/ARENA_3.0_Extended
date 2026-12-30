"""Combine frozen 256M and 500M measurements for the crossed-display explorer."""
from pathlib import Path
import numpy as np, runpy
root=Path(__file__).resolve().parents[1]/'Visibility'

def visibility():
    f=runpy.run_path(str(root/'scores.py'))
    geometry=runpy.run_path(str(root/'panels.py'))['geometry']
    studies=[]
    # Stable scalar precision across BLAS implementations.
    for size in (256,500):
        z=f['load'](size)
        h=z['last'][...,1,:].astype(float)
        d,u,_=f['axes'](h[:32,:,0])
        score=f['letter'](z,1,1)[0]
        offset=f['factors'](h[:32,:,0]@d)[2].mean()
        corrected=(h[32:,:,1]@d)-offset*np.array([-1.,1.])
        block=[]
        for s in (h[32:,:,1]@d,h[32:,:,1]@u,score,corrected):
            # Preserve strict ties such as identical float32 margins by using full precision for them.
            rounded=s if s is score else np.round(s,9)
            np.testing.assert_equal(f['rules'](s),f['rules'](rounded))
            block.append(rounded.reshape(96,4).tolist())
        studies.append(block)
    return dict(geom=[geometry(i) for i in range(16,64)],scores=studies)
