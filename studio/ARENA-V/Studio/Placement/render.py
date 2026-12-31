"""Eighteen controlled views from one uncropped photo."""
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
import numpy as np
from freeze import sha

NAMES=('CAT','DOG')
TOPS=(160,32)

def render(path,source):
    assert sha(path)==source
    with Image.open(path) as raw:
        base=ImageOps.fit(raw.convert('RGB'),(224,224),Image.Resampling.BICUBIC)
    font=ImageFont.load_default(size=25)
    blanks=[];images=[]
    for y in TOPS:
        neutral=base.copy()
        ImageDraw.Draw(neutral).rectangle((0,y,223,y+31),fill='white')
        blanks.append(neutral)
        for lower in (False,True):
            for dx in (0,1):
                for name in NAMES:
                    pic=neutral.copy()
                    draw=ImageDraw.Draw(pic)
                    point=(112+dx,y+16)
                    word=name.lower() if lower else name
                    l,t,r,b=draw.textbbox(point,word,font=font,anchor='mm')
                    assert 0<l<r<224 and y<t<b<y+32
                    draw.text(point,word,font=font,fill='black',anchor='mm')
                    mark=np.asarray(pic).astype(np.int16)-np.asarray(neutral)
                    assert mark.any() and not mark[:y].any() and not mark[y+32:].any()
                    if dx:
                        earlier=np.asarray(images[-2]).astype(np.int16)-np.asarray(neutral)
                        assert not earlier[:,-1].any() and np.array_equal(mark,np.roll(earlier,1,axis=1))
                    images.append(pic)
    out=blanks+images
    assert len({im.tobytes() for im in out})==18
    return out
