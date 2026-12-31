"""Small independent arithmetic examples for the ten paper walks. Standard library only."""
import argparse
from itertools import product
from math import exp, isclose
from statistics import mean


def check(got, expected, tolerance=1e-8):
    if not isclose(got, expected, abs_tol=tolerance, rel_tol=0.0):
        raise AssertionError((got, expected))


def framework():
    def margin(a, b):
        return a*b + (1-a)*(-2)
    y = [margin(a, b) for a, b in ((.8, 1), (.2, 1), (.8, 0), (.2, 0))]
    for m, ref in zip(y, [.4, -1.4, -.4, -1.6]):
        check(m, ref)
    joint = y[3] - y[2] - y[1] + y[0]
    check(joint, .6)
    def norm_product(a, b):
        return sum((sum(x*y for x,y in zip(row,col)))**2
                   for row in a for col in zip(*b))**.5
    a, b = [[1,0],[0,0]], [[0,1],[0,0]]
    check(norm_product(a, b), 1)
    check(norm_product(b, a), 0)
    return f'joint minus separate gains {joint:+.2f}'


def induction():
    rows = [(4., 3.4, 80), (4.2, 4., 79), (4.6, 4., 49)]
    benefit = [a-b for a,b,_ in rows]
    for b,ref in zip(benefit,[.6,.2,.6]):
        check(b,ref)
    drops = [rows[0][2]-n for _,_,n in rows[1:]]
    check(drops[0],1)
    check(drops[1],31)
    return f'early minus late loss {[round(b, 2) for b in benefit]}, accuracy drops {drops} pp'


def superposition():
    p = .1
    threshold = p*(1-p)/2
    for c in (0,p*p,threshold,p):
        masses = [1-2*p+c, p-c, p-c, c]
        scores = [0.,0.,0.,0.]
        for mass,(x,y) in zip(masses,product((0,1), repeat=2)):
            h=x-y
            candidates = [(max(0,h), max(0,-h)), (x,p), (h,-h), ((x+y)/2,(x+y)/2)]
            for j,(a,b) in enumerate(candidates):
                scores[j]+=mass*((a-x)**2+(b-y)**2)
        for actual, ref in zip(scores, (2*c,p*(1-p),2*p,p-c)):
            check(actual,ref)
    box = (-.05,.05)
    check(min(.1*x-.1*y for x,y in product(box,repeat=2)), -.01)
    check(min(.1*x-.1*x for x in box),0)
    return f'signed pair and constant rival tie at joint mass {threshold:.3f}'


def ioi():
    check(round(100*(1-.46/3.56)),87)
    check(round(100*(3.09/3.56)),87)
    model, circuit = {'a','b'}, {'a'}
    def f(nodes):
        return int(bool(nodes))
    check(f(model)-f(circuit),0)
    check(f(circuit)-f(circuit-{'a'}),1)
    check(f(model-{'a'})-f(circuit-{'a'}),1)
    return f'preservation {1-.46/3.56:.3%}, selected discrepancy {3.09/3.56:.3%}'


def patching():
    logits = [(0,0,2),(3,3,2),(1,0,2)]
    p=[exp(row[0])/sum(map(exp,row)) for row in logits]
    gaps=[x-y for x,y,z in logits]
    for got, ref in zip(p,[.1065,.4223,.2447]):
        check(got,ref,.00005)
    for got, ref in zip(gaps,[0,0,1]):
        check(got,ref)
    return f'three-way probabilities {[round(x,4) for x in p]}, binary margins {gaps}'


def atp():
    sigmoid=lambda x:1/(1+exp(-x))
    p=sigmoid(8)
    local=-16*p*(1-p)
    exact=sigmoid(-8)-p
    check(local,-.00536,.00001)
    check(exact,-.99933,.00001)
    def cost(order,budget,k):
        return budget+1+max(order.index(h) for h in 'ABCDE'[:k])
    for k,i,j in [(1,2,4),(2,6,5)]:
        check(cost('ACDEB',1,k),i)
        check(cost('CABDE',2,k),j)
    check(mean(1-2*b for b in (0,1)),0)
    return f'Taylor {local:.5f}, true {exact:.5f}, missed-site probability {1-20/100:.0%}'


def abstraction():
    for source_u,base_v,source_v in product((0,1),repeat=3):
        hybrid = (source_u==base_v)
        copied = (source_u==source_v)
        check(hybrid==copied,base_v==source_v)
    margins = [-4,.9,.9]
    fldd=mean(1-x for x in margins)
    flips=mean(x<0 for x in margins)
    check(fldd,5.2/3)
    check(flips,1/3)
    q=1/(2**.5)
    check(2+q*(-4*q),0)
    check(q*(-4*q),-2)
    return f'mean FLDD {fldd:.2%}, predicted counterfactual {flips:.2%}'


def sae():
    rates=[.81*f/.0013 for f in (.0001,.001)]
    check(rates[0],81/1300)
    check(rates[1],810/1300)
    # One physical factorization, three scales.
    for a in (1, 3, 10):
        code=max(0,(.8-.2)/a)
        check(a*4*code,2.4)
        check(abs(code),.6/a)
    return f'possible recalls {rates[0]:.2%}, {rates[1]:.2%}'


def tracing():
    edge = 3*(.8-.5)
    check(edge,.9)
    check(max(0,-.7)-max(0,edge-.7),-.2)
    check(-.5*3-.7-(edge-.7),-2.4)
    native = lambda x:x*x
    learned = lambda x:x
    correction=native(2)-learned(2)
    check(learned(2)+correction,native(2))
    check(native(3)-learned(3)-correction,4)
    return f'direct edge {edge:.2f}, target activity {max(0,edge-.7):.2f}'


def faithfulness():
    native=lambda x:x+x*x
    learned=lambda x:-x+3*x*x
    for x in (.05,.5,2/3,1):
        err_j=abs(native(x)-x)
        err_t=abs(native(x)-learned(x))
        check(err_j,x*x)
        check(err_t,2*x*(1-x))
        if x==2/3:
            check(err_t,err_j)
        else:
            check(err_t<err_j,x>2/3)
    check(.5**2*(1-.5)**2,1/16)
    rr=((1**2+0**2)/(1**2+10**2))**.5
    return f'tie at 2/3, relative RMS of missing only the smaller effect {rr:.4f}'


CASES = [framework, induction, superposition, ioi, patching, atp, abstraction, sae, tracing, faithfulness]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',nargs='?',type=int,choices=range(1,11))
    args=parser.parse_args()
    for i,func in enumerate(CASES,1):
        if args.case is None or i==args.case:
            print(f'{i:02} {func.__name__} · {func()}')
