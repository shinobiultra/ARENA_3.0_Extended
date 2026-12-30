"""Original RGB fixtures for the Processor lesson. No internet or model calls."""
import numpy as np
from PIL import Image

PATCH, MERGE, TEMPORAL = 14, 2, 2
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
START, END, VISUAL = 151652, 151653, 151655
# The source mark covers [top:bottom, left:right]. All coordinates are zero-based.
BOX = (43, 46, 50, 53)


def raster(height, width):
    """The three channels use different functions of row and column."""
    y, x = np.indices((height,width))
    return np.stack((55+(5*x+3*y)%79, 97+(x+3*y)%67, 140+(x+2*y)%89),axis=-1).astype(np.uint8)


def inputs():
    original = raster(101,161)
    marked = original.copy()
    t,l,b,r = BOX
    marked[t:b,l:r] = [236,59,32]
    return [original,marked,raster(62,115),raster(24,35)]


def resized(array, hw):
    """Pillow takes width first. The rest of the lesson uses height first."""
    return np.asarray(Image.fromarray(array).resize((hw[1],hw[0]),Image.Resampling.BICUBIC))


def normalize(rgb):
    """Rescale once in float64, downcast and standardize in float32."""
    a = (rgb.astype(np.float64)*(1/255)).astype(np.float32)
    return (a-np.array(MEAN,np.float32))/np.array(STD,np.float32)


def span(n):
    """A synthetic token fragment. No tokenizer or chat template is invoked."""
    return [START] + [VISUAL]*n + [END]


def sprites():
    """Two independent binary tasks. Red contains a bar, green a letter."""
    objects = np.zeros((2,28,28),dtype=np.int16)
    letters = np.zeros_like(objects)
    objects[0,4:24,10:18] = 1
    objects[1] = objects[0].T
    letters[:,8:21,8] = 1
    letters[:,8:21,19] = 1
    letters[0,14,9:19] = 1
    letters[1,20,9:19] = 1
    return objects,letters


def panel():
    """Complete 2 × 2 factorial with two uniform control tiles per scene."""
    obj,letter = sprites()
    rows = []
    signs = []
    for a,b in ((0,0),(0,1),(1,0),(1,1)):
        x = np.full((56,112,3),100,dtype=np.uint8)
        x[:28,:28,0] += (120*obj[a]).astype(np.uint8)
        x[:28,28:56,1] += (120*letter[b]).astype(np.uint8)
        x[28:,:28] = 140
        x[28:,28:56] = 160
        rows.append(x)
        signs.append([1-2*a,1-2*b])
    return np.stack(rows), np.array(signs)


def variants(x):
    """Change canvas size, low-pass the pixels or exchange complete 28 px tiles."""
    large = np.full((len(x),112,224,3),100,dtype=np.uint8)
    large[:,:56,:112] = x
    # Deliberate external resize cycle. The Qwen processor is not involved.
    low = np.stack([resized(resized(row,(14,28)),(56,112)) for row in x])
    moved = x.copy()
    moved[:,:28,:56],moved[:,28:,:56] = x[:,28:,:56],x[:,:28,:56]
    clean = x.copy()
    clean[:,:28,:56] = 100
    control = x.copy()
    control[:,28:,:56] = 100
    # Same signed per-channel change as erasure, six rows lower inside
    # the bottom tiles. Each cue has equal ink for both sign choices.
    ink = np.roll(x[:,:28,:56].astype(np.int16)-100,6,axis=1)
    matched = x.copy()
    fixed = x.copy()
    for template,target in ((ink,matched),(ink[:1],fixed)):
        lower = x[:,28:,:56].astype(np.int16)-template
        if lower.min() < 0 or lower.max() > 255:
            raise ValueError('These controls require the supplied scenes.')
        target[:,28:,:56] = lower
    return dict(native=x, padded=large, cropped=large[:,:56,:112], filtered=low,
                swapped=moved, erased=clean, control=control, matched=matched, fixed=fixed)
