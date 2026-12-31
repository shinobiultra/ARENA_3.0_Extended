"""Reproduce the two illustrative rows in Case.md with NumPy and main.npz."""
from pathlib import Path
import sys
import numpy as np


def verify(path):
    with np.load(path,allow_pickle=False) as d:
        np.testing.assert_array_equal(d["readers"][2:],["least","ridge"])
        names,y=d["id"],d["y"]
        m=y[:,None,None]*d["scores"][:,:,2:]
        j=np.array([2,3,6,7,10,11,14,15])
        q=np.clip(d["gram"][:,j,j+2,None],-1,1)
    # From frozen.npz. Scores and display Grams alone do not identify these.
    L=np.array([238.8447787375424,39.85490650655673])
    c=np.array([4.1589044615299855,.19565636734517106])
    m0,m1=m[:,j],m[:,j+2]
    bias=y[:,None,None]*c
    a=m0-bias
    r=np.sqrt(2-2*q)
    R=(1-q)*a
    D=np.sqrt(np.maximum(0,(1-q*q)*(L*L-a*a)))
    cap=np.where(-a>=L*q,bias-L,m0-R-D)
    ball=m0-r*L
    # Independent angular solution checks the branch and bias.
    theta=np.arccos(np.clip(a/L,-1,1))+np.arccos(q)
    np.testing.assert_allclose(cap,bias+L*np.cos(np.minimum(theta,np.pi)),atol=2e-10,rtol=0)
    assert (cap<=np.minimum(m0,m1)+2e-10).all() and (ball<=cap+2e-10).all()

    same=(m[:,2:]>0).all((1,2)) & (cap[:,:,1]>0).all(1)
    centered=(m0[:,:,1]>0).all(1)
    examples=[same[:,None] & (cap[:,:,0]<=0), centered[:,None] & (m1[:,:,1]<0)]
    keys=[(0,"Abyssinian_151",2),(1017,"great_pyrenees_136",14)]
    # Published rows in order. The tolerance is half the final decimal place.
    rows=[
        [[2.906760,2.947175,-.001045,-.039370,-.004035,.298046,-6.848420,-6.851636],
         [2.381976,2.438255,.001825,-.058104,-.035744,1.464216,.754605,.753638]],
        [[.081254,.023192,.006703,.051359,.003826,.005554,-13.347972,-13.348694],
         [.081317,-.139894,.000438,.220772,.098557,.036106,-2.159174,-2.159676]]]
    for mask,key,chord,expected in zip(examples,keys,[.040856644,.056228766],rows,strict=True):
        i,k=np.argwhere(mask)[0]  # roster order, then centered slot order
        assert (i,names[i],j[k])==key
        assert (-a[i,k]<L*q[i,k]).all() and (D[i,k]>0).all()
        fall=m0[i,k]-m1[i,k]-R[i,k]
        rho=fall/D[i,k]
        cutoff=(m0[i,k]-R[i,k])/D[i,k]
        np.testing.assert_array_equal(rho>=cutoff,m1[i,k]<=0)
        print(names[i],i,j[k],"→",j[k]+2,"chord",round(r[i,k,0],9))
        print("least then ridge · centered shifted radial tangent rho cutoff cap ball")
        table=np.column_stack((m0[i,k],m1[i,k],R[i,k],fall,rho,cutoff,cap[i,k],ball[i,k]))
        np.testing.assert_allclose(table,expected,atol=5e-7,rtol=0)
        np.testing.assert_allclose(r[i,k,0],chord,atol=5e-10,rtol=0)
        with np.printoptions(precision=6,suppress=True):
            print(table)
        print("min over eight caps",cap[i].min(0).round(6))
        print("shift errors",(m1[i]<=0).sum(0))
    np.testing.assert_allclose(cap[0].min(0),[-11.364206,.472316],atol=5e-7,rtol=0)
    assert (m[1017,2:,0]>0).all() and (m1[1017,:,1]<=0).sum()==1


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("main.npz"))
