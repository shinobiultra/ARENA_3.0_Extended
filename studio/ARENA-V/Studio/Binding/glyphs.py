"""Small synthetic visual question answering task, fully local and deterministic."""
import math
import torch
from torch import nn
import torch.nn.functional as F

WORDS = ("vertical", "horizontal", "X", "diamond")
COLORS = ("red", "green", "blue", "yellow")
RGB = torch.tensor([[.95,.10,.10],[.12,.87,.12],[.1,.2,1.],[.95,.85,.05]])
MASKS = torch.zeros(4,4,4)
MASKS[0,:,1:3] = 1
MASKS[1,1:3,:] = 1
MASKS[2] = torch.eye(4) + torch.eye(4).flip(1)
MASKS[3] = 1 - MASKS[2]


def scenes(n, seed, split="train"):
    """Generate scene identities and color indices in raster order and a query identity."""
    g = torch.Generator().manual_seed(seed)
    obj = torch.rand(n,4,generator=g).argsort(1)
    color = torch.randint(4,(n,4),generator=g)
    query = torch.randint(4,(n,),generator=g)
    if split == "train":
        color[obj==0] = torch.randint(1,4,(n,),generator=g)
    elif split in ("held", "distractor"):
        color[obj==0] = 0
        query = torch.zeros(n,dtype=torch.long) if split=="held" else torch.randint(1,4,(n,),generator=g)
    elif split != "all":
        raise ValueError(split)
    return obj, color, query


def render(obj, color, style="swatch"):
    """Return [B,3,12,12] with four 6x6 RGB tiles."""
    B = len(obj)
    tile = torch.zeros(B,4,3,6,6)
    marker = MASKS[obj][:,:,None]
    ink = RGB[color][:,:,:,None,None]
    if style=="swatch":
        tile[:,:,:,:4,1:5] = marker
        tile[:,:,:,4:,:] = ink
    elif style=="ink":
        tile[:,:,:,1:5,1:5] = marker*ink
    else:
        raise ValueError(style)
    return tile.reshape(B,2,2,3,6,6).permute(0,3,1,4,2,5).reshape(B,3,12,12)


def labels(obj,color,query):
    return color[obj==query[:,None]]


def attention(q,k,v):
    """Reference attention. Use your own function in the first notebook."""
    a = (q @ k.transpose(-2,-1) / math.sqrt(q.size(-1))).softmax(-1)
    return a, a @ v


class Reader(nn.Module):
    """A single cross-attention transformer block. One query token reads four tiles."""
    def __init__(self, attend=attention, width=32, heads=4):
        super().__init__()
        self.heads = heads
        self.dim = width//heads
        self.attend = attend
        self.patch = nn.Conv2d(3,width,kernel_size=6,stride=6)
        self.word = nn.Embedding(4,width)
        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.q = nn.Linear(width,width,bias=False)
        self.k = nn.Linear(width,width,bias=False)
        self.v = nn.Linear(width,width,bias=False)
        self.out = nn.Linear(width,width,bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Linear(64,width))
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))

    def project(self, image, query):
        B = len(image)
        t = self.word(query)[:,None,:]
        p = self.ln_kv(self.patch(image).flatten(2).transpose(1,2))
        def split(x):
            return x.reshape(B,-1,self.heads,self.dim).transpose(1,2)
        return t,split(self.q(self.ln_q(t))),split(self.k(p)),split(self.v(p))

    def decode(self, t, z):
        x = t+self.out(z.transpose(1,2).reshape(len(t),1,-1))
        return self.readout((x+self.mlp(x))[:,0])

    def forward(self, image, query):
        t,q,k,v = self.project(image,query)
        a,z = self.attend(q,k,v)
        return self.decode(t,z)


def fit(style="swatch", seed=9, attend=attention, steps=260, loss_fn=None, stream=10000):
    """Same initialization, stream of examples and optimizer across renderers."""
    torch.manual_seed(seed)
    model = Reader(attend=attend)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004)
    history = []
    for step in range(steps):
        obj,color,q = scenes(96,stream+step)
        pred = model(render(obj,color,style),q)
        y = labels(obj,color,q)
        loss = (loss_fn or F.cross_entropy)(pred,y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%25==0 or step==steps-1:
            history.append((step,float(loss.detach()),float((pred.argmax(-1)==y).float().mean())))
    return model.eval(),history
