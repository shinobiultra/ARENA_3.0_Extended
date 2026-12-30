from sympy import Poly, Rational as R, expand, intervals, oo, sqrt, symbols, sympify

t = symbols("t")
for arm in ("clean", "alone", "joint"):
    for s in (-1, 1):
        cap = (25 if arm == "joint" else 30) if s == -1 else oo
        N = Q = C = R(0)
        for k, a, b, tag in [
            (32,0,0,"-"), (8,0,R(1,5),"-"), (7,6,0,"-"),
            (1,6,0,"alone"), (1,6,R(1,5),"-"), (1,6,R(1,5),"joint")
        ]:
            h = a - int(tag == arm) + s*t*b
            # The ReLU branch stays fixed inside this open interval.
            u, v = [z if sympify(z).subs(t, 1) > 0 else 0 for z in (h, s*t*h)]
            N += R(k,50)*(a*u+b*v)
            Q += R(k,50)*(u*u+v*v)
            C += R(k,50)*(a*a+b*b)
        assert C == R(901,125)
        N, Q = expand(N), expand(Q)
        P = Poly(2*N.diff(t)*Q - N*Q.diff(t), t)
        roots = intervals(P, eps=R(1,10**18), inf=0, sup=None if cap == oo else cap)
        candidates = [R(0)] + [(lo+hi)/2 for (lo,hi), mult in roots]
        if cap != oo:
            candidates.append(R(cap))
        # w_A=0 and t beyond the first joint-row kink are ruled out above.
        loss, r = min(((C-N*N/Q).subs(t,r), r) for r in candidates)
        print(arm, s, float(loss), float(r*sqrt((N/Q).subs(t,r))))
