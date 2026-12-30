from collections import Counter
base = [('a','x','train'), ('b','x','test'), ('c','y','train'), ('d','z','test')]
swap = [('b','x','train'), ('a','x','test'), *base[2:]]
assert [r[1:] for r in base] == [r[1:] for r in swap]
assert Counter(r[0] for r in base) == Counter(r[0] for r in swap)
assert len({(i,f) for i,_,f in base} - {(i,f) for i,_,f in swap}) == 2
