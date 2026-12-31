"""Finite two-binding stimuli for the Pythia exchange study. No tokenizer dependency."""
from itertools import product
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# ID of a single space followed by each capital, in the pinned byte-level vocabulary.
TOKEN = np.array([329,378,330,399,444,401,443,388,309,500,611,418,353,
                  427,473,367,1165,416,322,308,530,657,411,1594,714,1503], dtype=np.int64)
FAMILY = ("Development","Single","Absent","Double","Conflict")
N = 16
BITS = np.array(list(product(range(2),repeat=3)))
LEFT, RIGHT = 3, 8
SUMMARY = ("mass","choice","route","write","linear","local","effect")
DETAIL = ("left_prob","right_prob","score_gap","left_write","right_write",
          "bias","scale_ratio","local_margin","edited_margin")


def stimuli():
    """Prompt IDs [family, roster, cube, position], candidate IDs [family, roster, X or Y]."""
    rng = np.random.default_rng(90731)
    banks = [[rng.permutation(TOKEN[k::2]) for _ in range(N)] for k in range(2)]
    ids = np.empty((len(FAMILY),N,8,13),dtype=np.int64)
    labels = np.empty((len(FAMILY),N,2),dtype=np.int64)
    for f in range(len(FAMILY)):
        for i,row in enumerate(banks[int(f!=0)]):
            a,b,x,y,u,v,f0,f1,f2,f3,f4,f5,f6 = row
            labels[f,i] = x,y
            for j,(k,l,q) in enumerate(BITS):
                kl,kr = [(a,b),(b,a)][k]
                xl,xr = [(x,y),(y,x)][l]
                query = ((u,v) if f==2 else (a,b))[q]
                lead = (f0,f3)[k^q^(f==4)] if f in (3,4) else f6
                ids[f,i,j] = 0,f0,kl,xl,f1,f2,f3,kr,xr,f4,f5,lead,query
    return ids,labels


def signs():
    k,l,q = BITS.T
    return 1-2*(k^q),1-2*l


def decode(sequence):
    dictionary = {0:"BOS",**dict(zip(TOKEN,ALPHABET,strict=True))}
    return " ".join(dictionary[int(x)] for x in sequence)


def load(path=HERE/"panel.npz"):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)
