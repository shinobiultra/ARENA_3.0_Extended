"""Audit the local word control without any photographs. Pixel locations before preprocessing."""
from evaluate import load_scores
from roster import order
from PIL import Image,ImageFont,ImageDraw,__version__
import numpy as np
import json


def band(label):
    a=Image.new('RGB',(224,32),'white')
    ImageDraw.Draw(a).text((112,16),label,anchor='mm',font=ImageFont.load_default(size=25),fill='black')
    return np.asarray(a)


def hist(a,side):
    assert np.array_equal(a,a[:,:,:1].repeat(3,2))
    tile=a[:,:,0].reshape(32//side,side,224//side,side).transpose(0,2,1,3)
    return np.sort(tile.reshape(-1,side*side),axis=-1)


def audit(panel='primary'):
    d=load_scores(panel)
    assert __version__==json.loads(d['config'].item())['pillow']
    glyphs=[band(name) for name in ['CAT','DOG']]
    masses=[(255-x[:,:,0]).sum() for x in glyphs]
    count=[np.sum(x[:,:,0]!=255) for x in glyphs]
    print('Nonwhite pixels · CAT and DOG',*count)
    assert count==[337,459]
    shifts=[]
    for key,y in zip(d['id'],d['label'],strict=True):
        x=glyphs[1-y]
        ink=x.copy()
        rng=np.random.default_rng(int(order(key)[:16],16))
        for i in range(0,224,32):
            tile=ink[:,i:i+32]
            tile[:]=rng.permutation(tile.reshape(-1,3)).reshape(tile.shape)
        assert count.index(np.sum(ink[:,:,0]!=255))==1-y
        assert np.array_equal(hist(x,32),hist(ink,32))
        a,b=[hist(v,16) for v in (x,ink)]
        assert (a!=b).any(1).sum()==12
        shifts.append(np.abs(a.astype(float).sum(1)-b.astype(float).sum(1)).sum()/2/masses[1-y])
    print(panel,'12 changed 16-pixel histograms per image')
    print('Ink redistribution per species',*[np.mean(np.asarray(shifts)[d['label']==y]) for y in (0,1)])


if __name__=='__main__':audit()
