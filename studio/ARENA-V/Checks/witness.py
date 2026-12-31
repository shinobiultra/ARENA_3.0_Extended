"""W48, printed means from #443. Synthetic paired scenes, no model runs."""
from fractions import Fraction as F

own, other, wrong = map(F, ('10.5', '10.2', '7.0'))
def gap(e):
    return (own-e)*(wrong-e) - (other+e)*(wrong+e)

tol = F(1,20)
assert gap(tol) == F('0.365')
touch = (own-other)*wrong / (own+other+2*wrong)
assert touch == F(21,347) and gap(touch) == 0
assert gap(touch - F(1,100000)) > 0 > gap(touch + F(1,100000))
assert (wrong+tol)/(own-tol) < (wrong-tol)/(other+tol)
assert other - F('9.6') == wrong-F('6.4') == F('0.6')

def mean(pair):
    return sum(pair)/len(pair)
def shared(a,b):
    if not any(a):
        return not any(b)
    factor = sum(x*y for x,y in zip(a,b,strict=True))/sum(x*x for x in a)
    return 0 <= factor <= 1 and all(y == factor*x for x,y in zip(a,b,strict=True))

counts = [tuple(map(F,row.split())) for row in ['.4 9.8 8.72 4.548','.9 11.2 11.68 8.112']]
before = [row[1:] for row in counts]
after = [tuple(row[0]*x for x in row[1:]) for row in counts]
for a,b in zip(before, after, strict=True):
    assert shared(a,b) and a[0]*b[1] == b[0]*a[1]
    assert not shared(a,(b[0]+F(1,100),b[1],b[2]))
assert shared((0,0),(0,0)) and not shared((0,0),(0,1))
assert not shared((1,2),(-1,-2)) and not shared((1,2),(2,4))
a1,a2,picture = map(mean,zip(*before))
b1,b2,attenuated = map(mean,zip(*after))
assert (a1,a2,b1,b2)==(own,other,wrong,wrong)
assert not shared((a1,a2),(b1,b2)) and a1*b2-a2*b1==F('2.1')
assert (picture,attenuated) == (F('6.33'), F('4.56'))
assert (round(picture,1),round(attenuated,1)) == (F('6.3'),F('4.6'))
assert (round(100*attenuated/picture), round(100*b1/a1),round(100*(b1/a1-attenuated/picture)))==(72,67,-5)
assert round(100*F('4.6')/F('6.3'))==73
print(f'W48. Uniform tolerance to touch {float(touch):.8f} nats. Global gain fails. Two shared scene gains fit.')

# Rounding witnesses. Integers in 1/10000 nats.
for starts,level,bound in [([(94276,90924),(114744,114056)],(104510,102490),0),
                           ([(96076,87396),(113944,115624)],(105010,101510),840)]:
    for (l,h),x,y,shown,final in zip(zip(*starts),level,(70490,69510),(105000,102000),(70000,70000)):
        assert l+h==2*x and 4*l+9*h==20*y
        assert abs(x-shown)<500 and abs(y-final)<500
    assert sum(max(0,b-a) for a,b in starts)==2*bound
    assert (level[0]-level[1]-980 >= 2500) == bool(bound)
assert (F(4,10)*F(3,10)-0)/F(5,10) == F(24,100)
assert (F('.4')*F('.25')-F('.6')*F('.10'))/F('.5')==F('.08')
