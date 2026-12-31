"""Generate keyed geometry pairs without reference to model outcomes."""
import numpy as np
from PIL import Image,ImageDraw

def geometry(k):
    rng=np.random.default_rng(99823+k)
    return tuple(int(rng.integers(a,b)) for a,b in
        ((94,163),(88,136),(192,321),(-15,16),(225,255),(8,52),(110,166),(236,256)))

def render(scene):
    width,half_height,cy,dx,sat,low,gray,bg=geometry(scene//2)
    color=(sat,low,low) if scene%2==0 else (low,low,sat)
    views=[]
    for visible in range(2):
        image=Image.new('RGB',(512,512),(bg,)*3)
        pen=ImageDraw.Draw(image)
        for side in range(2):
            cx=128+256*side+dx
            box=(cx-width//2,cy-half_height,cx+width//2,cy+half_height)
            pen.rectangle(box,fill=color if visible==side else (gray,)*3,outline=(22,)*3,width=4)
        views.append(image)
    return views

def question(book,side):
    target=('left','right')[side]
    options=('A: red. B: blue. C: hidden.','A: hidden. B: blue. C: red.')[book]
    return (f'There are two panels. Gray means hidden. What color is the {target} panel? '
            f'{options} Answer with just A, B or C.')

if __name__=='__main__':
    assert len({geometry(i) for i in range(64)})==64
    for i in range(128):
        assert len(render(i))==2
