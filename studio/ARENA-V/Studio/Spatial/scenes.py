"""Small fixed family of colored circles. No image or model files required."""
import numpy as np

RED = (220,44,45)
BLUE = (38,83,216)
SALT = 710000
N = 64
SMOKE = 701000
TIMES = (500,150)
NAMES = ("red","blue")
SIDES = ("left","right")


def descriptions():
    """Order for first four rows is (first color, first position)."""
    def caption(i,j,d):
        return f"a {NAMES[i]} circle on the {SIDES[d]} and a {NAMES[j]} circle on the {SIDES[1-d]}."
    return [caption(m,1-m,d) for m in range(2) for d in range(2)] + [
        caption(0,0,0),caption(1,1,0)]


def draw(seed):
    """Return layout, four RGB drawings, and a single standard-normal noise tensor."""
    g = np.random.default_rng(seed)
    radius = g.integers(31,49)
    gray = g.integers(205,246)
    left,right = [64,192] + g.integers(-10,11,2)
    a,b = g.integers(88,169,2)
    y,x = np.ogrid[:256,:256]
    l = (x-left)**2 + (y-a)**2 <= radius**2
    r = (x-right)**2 + (y-b)**2 <= radius**2
    assert (l&r).sum()==0 and l.sum()==r.sum()>0
    drawings = np.full((4,256,256,3),gray,dtype=np.uint8)
    for pic,lc,rc in zip(drawings,(RED,BLUE,RED,BLUE),(BLUE,RED,RED,BLUE),strict=True):
        pic[l],pic[r]=lc,rc
    return (np.array([radius,gray,left,right,a,b],dtype=np.int16),
            drawings,g.standard_normal((4,32,32),dtype=np.float32))


def alpha():
    """Cumulative retained signal power. Index zero already includes one beta."""
    beta = np.linspace(.00085**.5,.012**.5,1000)**2
    return np.cumprod(1-beta)


def check_row(row,seed):
    """Fixed numeric contract shared by the recorder and the offline packer."""
    assert row['seed'].shape==() and row['seed']==seed
    assert row['manifest'].shape==()
    for k,shape in dict(grid=(2,2,2,2),low=(2,2,2),color=(2,2),permutation=(2,),
                        layout=(6,),tokens=(6,77),dist=(2,77)).items():
        assert row[k].shape==shape and np.isfinite(row[k]).all(),(seed,k)
    assert (row['permutation']>=0).all() and row['permutation'][0]<.001
    assert all((row[k]<=0).all() for k in ('color','low','grid'))
    assert np.issubdtype(row['tokens'].dtype,np.integer) and (row['tokens']>=0).all()
    assert (row['dist']>=0).all()
    np.testing.assert_array_equal(row['layout'],draw(int(seed))[0])
