# Recompute the three decisions and the aggregation sensitivity.
# Each tuple gives sums of Iso, Cause, min and lower endpoint in tenths of a point.
from statistics import mean
from fractions import Fraction as F
totals={
('E', 'PCA'): [(2112, 2533, 2064, 0), (1060, 2543, 760, 26), (158, 3146, 158, 0), (1347, 2115, 1347, 0), (1402, 1644, 1291, 0)] ,
('E', 'SAE'): [(4912, 1424, 1128, 391), (3144, 1681, 1483, 350), (2085, 1761, 362, 27), (3187, 1031, 741, 264), (2520, 765, 765, 61)] ,
('E', 'RLAP'): [(3096, 2770, 2313, 167), (4234, 1350, 1350, 1028), (753, 2601, 753, 31), (2902, 1146, 1146, 224), (2768, 982, 982, 378)] ,
('E', 'DBM'): [(3158, 3657, 2976, 843), (4158, 1624, 1624, 933), (627, 2847, 627, 62), (3278, 1076, 1076, 354), (2861, 1003, 1003, 359)] ,
('E', 'DAS'): [(3077, 4380, 3077, 1457), (3716, 1830, 1830, 1175), (2052, 2093, 570, 151), (3362, 1522, 1522, 884), (2593, 1550, 1550, 594)] ,
('E', 'MDBM'): [(3826, 3595, 3451, 1421), (3235, 1996, 1963, 908), (1804, 1963, 1082, 45), (2690, 1842, 1785, 532), (2508, 1553, 1553, 477)] ,
('E', 'MDAS'): [(5386, 3425, 3425, 2811), (4379, 1700, 1700, 1331), (3609, 352, 352, 186), (3521, 1356, 1356, 877), (3337, 1140, 1140, 550)] ,
('C', 'PCA'): [(1716, 2581, 1614, 0), (868, 2449, 675, 0), (314, 2636, 314, 0), (1396, 2446, 1396, 135), (1332, 2002, 1332, 0)] ,
('C', 'SAE'): [(4247, 1803, 1342, 246), (3167, 1033, 1031, 0), (1914, 1670, 490, 0), (2660, 1727, 1242, 413), (2384, 975, 842, 87)] ,
('C', 'RLAP'): [(2544, 3276, 1898, 164), (4045, 1968, 1839, 1217), (675, 2530, 675, 0), (2914, 1607, 1606, 575), (2718, 1213, 1213, 435)] ,
('C', 'DBM'): [(2776, 3445, 2632, 500), (3885, 1714, 1682, 747), (650, 2708, 650, 6), (3315, 1282, 1282, 599), (2496, 837, 837, 168)] ,
('C', 'DAS'): [(2437, 4518, 2437, 1138), (2119, 2537, 1659, 831), (1630, 2685, 1016, 344), (3107, 2616, 2565, 1723), (2168, 2360, 2168, 647)] ,
('C', 'MDBM'): [(3434, 3362, 2998, 955), (3322, 2147, 2147, 1160), (1832, 1955, 1134, 0), (2867, 2112, 2112, 979), (2364, 1515, 1515, 482)] ,
('C', 'MDAS'): [(5152, 3321, 3319, 2473), (4343, 2575, 2575, 1956), (3233, 1071, 1071, 443), (3420, 2455, 2455, 1875), (3039, 1832, 1787, 871)] ,
}
counts=[6,5,4,4,4]
table2=dict(zip("PCA SAE RLAP DBM DAS MDBM MDAS".split(),[(39.5,39.1),(48.6,46.8),(48.8,50.9),(52.2,49.8),(56.5,57.3),(53.7,53.9),(60.1,65.6)]))
for j,split in enumerate('EC'):
    d={k:[mean(F(t,10*n) for t,n in zip(col,counts)) for col in zip(*totals[split,k])] for k in table2}
    for k,(i,c,u,l) in d.items():
        assert abs(float((i+c)/2)-table2[k][j]) < .101
        assert l<=u<=min(i,c)
    for k in ('DAS','MDBM','MDAS'):
        i,c,u,l=d[k]
        print(split,k, [round(float(z),4) for z in [i,c,(i+c)/2,(35*i+65*c)/100,l,u]])
    di,dc=[a-b for a,b in zip(d['MDAS'][:2],d['DAS'][:2])]
    print('crossover',float(di/(di-dc)))
    assert max(d,key=lambda k:35*d[k][0]+65*d[k][1])==('DAS','MDAS')[j]
    assert max(d,key=lambda k:d[k][2])==('MDBM','MDAS')[j]
    assert max(d,key=lambda k:d[k][3])=='MDAS'
assert all(a[2]>b[2] for a,b in zip(totals['E','MDBM'],totals['E','MDAS']))
# Counterexample to a portable latent edit
def read(z): return z,z*z
for residual in [0,2]:
    outputs=[read(x+residual) for x in [-1,1]]
    print('residual',residual,outputs,[b-a for a,b in zip(*outputs)])
# Finite-difference rank of a scalar chain. Small singular value = |det|/large one.
for h in [1,.5,.25,.125]:
    a,b,c,d=1,2,h*h,8*h*h
    trace=a*a+b*b+c*c+d*d
    det=a*d-b*c
    hi=((trace+(trace**2-4*det**2)**.5)/2)**.5
    print(h,det,det/hi)
# Local derivative bound using h=.05, absolute error 1e-5, third derivatives <=24
e=24*.05**2/6+1e-5/.05
assert abs(e-.0102)<1e-12
print('second singular value lower bound',.4-2*e)
