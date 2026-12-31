"""Check the article's predictions independently of either student function."""
from pathlib import Path
import re
import torch as t

def read(s, ids):
    return s.diff(dim=2).gather(1, ids[:,None,None]).reshape(-1)

def gradient(s, ids, v):
    result = t.zeros_like(s)
    result[t.arange(s.shape[0]),ids] = t.stack((-v, v), dim=-1)
    return result

text = Path(__file__).with_name("Reorder.md").read_text(encoding="utf-8")
blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
assert len(blocks)==1
exec(blocks[0])
assert aligned.tolist()==[3.,-3.,1.,-1.]
assert stale.tolist()==[-3.,1.,-1.,3.]
assert (gradient(s[order], p, s.new_ones(4))[...,1] +
        gradient(s[order], p[order], s.new_ones(4))[...,1] == 1).all()
print("Same margin distribution and opposite decisions on every scene.")
