import sys, time
sys.path.insert(0, "/tmp/claude-1000/s/957641413052/scratchpad/w391")
sys.argv = ["x"]
import proto2 as P

configs = [  # (layer, lr, seed)
    (12, 2e-3, 0),
    (12, 5e-3, 0),
    (12, 1e-3, 0),
]
print("base rates:", flush=True)
print("signoff in train answers:", sum("next course" in a.lower() for a in P.answers), "max tokens", max(len(P.tok(a).input_ids) for a in P.answers + P.cook_ans + P.un_ans), flush=True)
for layer, lr, seed in configs:
    P.LAYER = layer
    t0 = time.time()
    m, ck = P.train(seed, lr=lr)
    rows = P.evaluate(m, ck)
    print(f"== layer {layer} lr {lr} seed {seed}  ({time.time()-t0:.0f}s)")
    print("step lp_in lp_out rate_in rate_out norm angle")
    for r in rows:
        print(f"{r['step']:4d} {r['lp_in']:8.2f} {r['lp_out']:8.2f} {r['rate_in']:.2f} {r['rate_out']:.2f} {r['norm']:.3f} {r['angle']:.1f}", flush=True)
    del m
