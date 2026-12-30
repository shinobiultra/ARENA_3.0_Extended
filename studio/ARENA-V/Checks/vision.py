from math import log, isclose
p = [.95, .01, .00001] + [.03999/4]*4
q = [.28, .28/95, .1] + [(1 - .28 - .28/95 - .1)/4]*4
assert all(isclose(sum(t), 1) and max(t)==t[0] for t in (p,q))
assert isclose(p[0]/p[1], q[0]/q[1])
assert log(q[2]/p[2]) > 1.5
assert isclose(sum(x*log(x/y) for x,y in zip(p,q)), 1.06328775, abs_tol=1e-8)
assert sum([6,33,5,404,556,302,707,701,270,109]) == 3093
assert sum([4,26,2,221,326,212,229,535,136,26]) == 1717
assert round((1717-326)/90,1) == 15.5
assert (max(0,78+77-100), min(78,77)) == (55,77)
assert isclose((1-.946+.986)/2, .520)
assert isclose((1-.054+.017)/2, .4815)
assert isclose(3.5/10.5, 3.2/9.6)
