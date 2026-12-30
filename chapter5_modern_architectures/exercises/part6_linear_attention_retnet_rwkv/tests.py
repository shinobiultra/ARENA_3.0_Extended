"""Independent CPU fixtures; student functions are passed explicitly."""
import numpy as np
import json
import itertools

def test_kernel_attention_parallel(fn):
    q=np.eye(3);v=np.array([[2.,1.],[3.,2.],[5.,4.]])
    np.testing.assert_allclose(fn(q,q,v),v)
    q=np.ones((3,1))
    np.testing.assert_allclose(fn(q,q,v),np.cumsum(v,axis=0)/np.arange(1,4)[:,None])
    np.testing.assert_allclose(fn(np.zeros((2,1)),np.ones((2,1)),v[:2]),0)
    for sign in [-1]:
        try:fn(q*sign,q,v)
        except ValueError:pass
        else:raise AssertionError("Negative features must be rejected")
    rng=np.random.default_rng(0);q,k,v=rng.random((5,3)),rng.random((5,3)),rng.normal(size=(5,2))
    for t,out in enumerate(fn(q,k,v)):
        w=np.array([sum(q[t]*k[s]) for s in range(t+1)])
        np.testing.assert_allclose(out,sum(w[s]*v[s] for s in range(t+1))/w.sum(),err_msg=f"wrong at token {t} when queries and keys differ")
    print("All tests in test_kernel_attention_parallel passed!")

def test_kernel_attention_recurrent(fn):
    q=np.array([[1.,0.],[1.,1.],[0.,1.]])
    k=np.array([[1.,0.],[0.,1.],[1.,1.]])
    v=np.array([[2.],[5.],[8.]])
    out,S,z=fn(q,k,v)
    want=[]
    for t in range(3):
        w=np.array([sum(q[t,f]*k[s,f] for f in range(2)) for s in range(t+1)])
        want.append([sum(w[s]*v[s,0] for s in range(t+1))/sum(w)])
    np.testing.assert_allclose(out,want)
    np.testing.assert_allclose(S,k.T@v);np.testing.assert_allclose(z,k.sum(0))
    v2=v.copy();v2[-1]=999
    np.testing.assert_allclose(fn(q,k,v2)[0][:-1],out[:-1])
    print("All tests in test_kernel_attention_recurrent passed!")

def test_retention_recurrent(fn):
    q=np.array([[1.,-1.],[2.,1.]]);k=np.array([[1.,2.],[-1.,1.]]);v=np.array([[3.],[5.]])
    init=np.array([[2.],[1.]]);old=init.copy();out,S=fn(q,k,v,.4,init)
    want=[]
    for t in range(2):
        state=.4**(t+1)*init+sum((.4**(t-s)*np.outer(k[s],v[s]) for s in range(t+1)),start=np.zeros_like(init))
        want.append(q[t]@state)
    np.testing.assert_allclose(out,want);np.testing.assert_allclose(init,old);np.testing.assert_allclose(S,state)
    print("All tests in test_retention_recurrent passed!")

def test_retention_chunkwise(fn):
    q=np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,2.],[2.,1.]])
    k=q[::-1].copy();v=np.arange(10.).reshape(5,2)
    want=np.array([sum((.7**(t-s)*(q[t]@k[s])*v[s] for s in range(t+1)),start=np.zeros(2)) for t in range(5)])
    state=sum((.7**(4-s)*np.outer(k[s],v[s]) for s in range(5)),start=np.zeros((2,2)))
    for chunk in [1,2,3,7]:
        actual,last=fn(q,k,v,.7,chunk)
        np.testing.assert_allclose(actual,want);np.testing.assert_allclose(last,state)
    print("All tests in test_retention_chunkwise passed!")

def test_rwkv_wkv(fn):
    k=np.array([[.2,-.3],[.5,.1],[-.2,.8]]);v=np.array([[1.,2.],[3.,4.],[7.,8.]])
    d=np.array([.4,.8]);u=np.array([.1,-.2]);want=[]
    for t in range(3):
        weights=np.array([np.exp(k[s])*d**(t-1-s) for s in range(t)]+[np.exp(u+k[t])])
        want.append((weights*v[:t+1]).sum(0)/weights.sum(0))
    np.testing.assert_allclose(fn(k,v,d,u),want)
    np.testing.assert_allclose(fn(k+1000,v,d,u),want,rtol=1e-12)
    assert np.isfinite(fn(k+1000,v,d,u)).all()
    print("All tests in test_rwkv_wkv passed!")

def test_rwkv_block(fn):
    x=np.array([[1.,-1.],[2.,0.],[0.,2.]])
    w={key:.5 for key in ["mix_k","mix_v","mix_r","mix_ck","mix_cr","decay"]};w["bonus"]=0.
    for key in ["K","V","R","O","CK","CV","CR"]:w[key]=np.eye(2)
    w["O"]=np.zeros((2,2));w["CV"]=np.zeros((2,2))
    np.testing.assert_allclose(fn(x,w),x)
    w["CV"]=np.eye(2);w["CR"]=np.zeros((2,2))
    z=(x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)
    np.testing.assert_allclose(fn(x,w),x+.5*np.maximum((z+np.vstack([np.zeros(2),z[:-1]]))*.5,0)**2)
    # Isolate a nonzero time branch. Enumerate its causal weights directly,
    # independently of time_mix/rwkv_wkv or any reference implementation.
    w["CV"]=np.zeros((2,2))
    w.update(mix_k=np.array([.2,.8]),mix_v=np.array([.7,.3]),
             mix_r=np.array([.4,.6]),decay=np.array([.4,.8]),bonus=np.array([.1,-.2]))
    w["K"]=np.array([[.5,-.3],[.2,.7]])
    w["V"]=np.array([[1.,.4],[-.2,.8]])
    w["R"]=np.array([[.6,-.5],[.3,.2]])
    w["O"]=np.array([[.7,.2],[-.1,.9]])
    shifted=np.vstack([np.zeros(2),z[:-1]])
    keys=(w["mix_k"]*z+(1-w["mix_k"])*shifted)@w["K"]
    values=(w["mix_v"]*z+(1-w["mix_v"])*shifted)@w["V"]
    gates=1/(1+np.exp(-((w["mix_r"]*z+(1-w["mix_r"])*shifted)@w["R"])))
    memory=np.empty_like(x)
    for t in range(len(x)):
        for c in range(x.shape[1]):
            history=[np.exp(keys[j,c])*w["decay"][c]**(t-1-j) for j in range(t)]
            weights=history+[np.exp(w["bonus"][c]+keys[t,c])]
            memory[t,c]=sum(weights[j]*values[j,c] for j in range(t+1))/sum(weights)
    np.testing.assert_allclose(fn(x,w),x+(gates*memory)@w["O"],rtol=1e-12,atol=1e-12)
    # Both halves at once, with every weight random and none of them zero or equal to another one.
    rng=np.random.default_rng(0);T,d,hidden=6,3,5
    w={name:rng.uniform(.1,.9,d) for name in ["mix_k","mix_v","mix_r","mix_ck","mix_cr","decay"]}
    w|={name:rng.normal(size=d) for name in ["bonus","ln1_b","ln2_b"]}|{name:rng.uniform(.5,2,d) for name in ["ln1_w","ln2_w"]}
    w|={name:rng.normal(size=(d,d)) for name in ["K","V","R","O","CR"]}|{"CK":rng.normal(size=(d,hidden)),"CV":rng.normal(size=(hidden,d))}
    x=rng.normal(size=(T,d));sigmoid=lambda a:1/(1+np.exp(-a))
    def normed(a,half):return (a-a.mean(-1,keepdims=True))/np.sqrt(a.var(-1,keepdims=True)+1e-5)*w[f"ln{half}_w"]+w[f"ln{half}_b"]
    def mixed(a,name):return np.array([w[name]*a[t]+(1-w[name])*(a[t-1] if t else 0) for t in range(T)])
    z=normed(x,1);keys,values=mixed(z,"mix_k")@w["K"],mixed(z,"mix_v")@w["V"]
    memory=np.empty((T,d))
    for t in range(T):
        weights=np.array([np.exp(keys[j])*w["decay"]**(t-1-j) for j in range(t)]+[np.exp(w["bonus"]+keys[t])])
        memory[t]=(weights*values[:t+1]).sum(0)/weights.sum(0)
    middle=x+(sigmoid(mixed(z,"mix_r")@w["R"])*memory)@w["O"]
    z=normed(middle,2)
    want=middle+sigmoid(mixed(z,"mix_cr")@w["CR"])*(np.maximum(mixed(z,"mix_ck")@w["CK"],0)**2@w["CV"])
    np.testing.assert_allclose(fn(x,w),want,rtol=1e-9,err_msg="Wrong with all weights in use. Does channel mixing see the stream after time mixing? Do both layer norms use their scale and shift, and both shifts their own mix?")
    print("All tests in test_rwkv_block passed!")

# ---------------------------------------------------------------- RWKV horizons, and recall against the number of pairs

def test_channel_memory_horizon(fn):
    w=np.log(np.array([1.,.5,.1]))   # decay exp(-exp(w)) = exp(-1), exp(-.5), exp(-.1)
    out=fn(w,.01)
    np.testing.assert_allclose(out,[np.ceil(np.log(100)/1),np.ceil(np.log(100)/.5),np.ceil(np.log(100)/.1)])
    for wi,hi in zip(w,out):
        d=np.exp(-np.exp(wi))
        assert d**hi<=.01+1e-12 and d**(hi-1)>.01-1e-12,"the horizon is the smallest lag whose weight is at most `remaining`"
    slow=fn(np.array([-40.]),.01)
    assert np.isfinite(slow).all() and slow[0]>1e12,"a channel with exp(-exp(w)) == 1.0 in floating point still has a finite horizon"
    np.testing.assert_allclose(fn(np.array([0.]),.5),[1.])
    try:fn(w,1.5)
    except ValueError:pass
    else:raise AssertionError("remaining outside (0, 1) must be rejected")
    print("All tests in test_channel_memory_horizon passed!")

def test_linear_attention_torch(fn):
    import torch as t
    g=t.Generator().manual_seed(0)
    for seq in (3,11):
        q,k,v=(t.randn(2,seq,4,generator=g,dtype=t.float64) for _ in range(3))
        out,state=fn(q,k,v)
        assert out.shape==(2,seq,4) and state.shape==(2,4,4),f"out {tuple(out.shape)}, state {tuple(state.shape)}: the state must be (batch, d, d) whatever the length"
        phi=lambda x:np.where(x>0,x+1,np.exp(x))
        qn,kn,vn=(x.numpy() for x in (q,k,v))
        for b in range(2):
            for step in range(seq):
                w=np.array([phi(qn[b,step])@phi(kn[b,s]) for s in range(step+1)])
                np.testing.assert_allclose(out[b,step].numpy(),(w[:,None]*vn[b,:step+1]).sum(0)/w.sum(),rtol=1e-9,err_msg=f"output at position {step}")
            np.testing.assert_allclose(state[b].numpy(),sum(np.outer(phi(kn[b,s]),vn[b,s]) for s in range(seq)),rtol=1e-9)
    v2=v.clone();v2[:,-1]+=100
    np.testing.assert_allclose(fn(q,k,v2)[0][:,:-1].numpy(),fn(q,k,v)[0][:,:-1].numpy(),err_msg="causal: a later value must not change an earlier output")
    inputs={"q":q,"k":k,"v":v};a,b=t.randn(2,11,4,generator=g,dtype=t.float64),t.randn(2,4,4,generator=g,dtype=t.float64)
    def loss(**x):
        out,state=fn(**x);return (a*out).sum()+(b*state).sum()
    leaves={name:x.clone().requires_grad_() for name,x in inputs.items()};loss(**leaves).backward()
    for name,x in inputs.items():
        assert leaves[name].grad is not None,f"The model trains through this function, but no gradient reaches `{name}`"
        nudge=1e-6*t.randn(x.shape,generator=g,dtype=t.float64);up,down=(loss(**{**inputs,name:x+sign*nudge}) for sign in (1,-1))
        np.testing.assert_allclose((leaves[name].grad*nudge).sum().item(),((up-down)/2).item(),rtol=1e-4,atol=1e-10,err_msg=f"The gradient of `{name}` is wrong: is a part of it detached?")
    print("All tests in test_linear_attention_torch passed!")

def test_recall_vs_pairs(fn,mqar_fn=None):
    import torch as t
    from chapter5_modern_architectures.exercises.part6_linear_attention_retnet_rwkv import utils
    class Reader(t.nn.Module):
        """Looks the key up in the sequence it is shown (the perfect memory); guesses value 0 at write positions."""
        def forward(self,keys,values):
            logits=t.zeros(*keys.shape,utils.N_VALUES);logits[...,0]=1
            for b in range(keys.shape[0]):
                for pos in range(keys.shape[1]):
                    if values[b,pos]==utils.N_VALUES:
                        src=(keys[b,:pos]==keys[b,pos]).nonzero()[0,0]
                        logits[b,pos]=0;logits[b,pos,values[b,src]]=1
            return logits
    class Guesser(t.nn.Module):
        def forward(self,keys,values):
            logits=t.zeros(*keys.shape,utils.N_VALUES);logits[...,3]=1;return logits
    out=fn({"reader":[Reader(),Reader()],"guess":[Guesser()]},(2,8))
    assert out["reader"].shape==(2,2) and out["guess"].shape==(1,2),"one row per model, one column per number of pairs"
    np.testing.assert_allclose(out["reader"],1.0,err_msg="a model that reads the memory exactly must get every query right (count queries only)")
    assert np.all(np.abs(out["guess"]-1/utils.N_VALUES)<.04),"always answering one value is right about 1/16 of the time"
    shuf=fn({"reader":[Reader()]},(2,8),shuffle_values=True)["reader"][0]
    assert shuf[1]<.25,"with the values shuffled among the pairs, a perfect reader drops towards chance"
    assert shuf[0]>shuf[1],"at 2 pairs a shuffle often leaves a value in place; at 8 it almost never does"
    assert .4<shuf[0]<.66,"at 2 pairs, a shuffle within each sequence leaves the values in place about half of the time: draw a new order for every sequence, and don't mix sequences"
    print("All tests in test_recall_vs_pairs passed!")


# ---------------------------------------------------------------- Part 4: replace one fact, keep the rest

def test_delta_memory(fn):
    eye = np.eye(3)
    red, blue = np.array([1.0, 0.0]), np.array([0.6, 0.8])
    keys, values = np.array([red, blue, red]), eye.copy()
    before = keys.copy(), values.copy()
    S = np.asarray(fn(keys, values))
    assert S.shape == (2, 3), f"The memory has shape {S.shape}; it should be (key, value) = (2, 3), as in Part 1"
    np.testing.assert_allclose(red @ S, [0, 0, 1], atol=1e-12, err_msg="After red -> C with step 1, red must read exactly C: subtract what red reads, then write")
    np.testing.assert_allclose(blue @ S, [-0.384, 0.64, 0.6], atol=1e-12, err_msg="Blue's read differs from the hand-worked example")
    np.testing.assert_array_equal(keys, before[0], err_msg="Don't change the keys")
    np.testing.assert_array_equal(values, before[1], err_msg="Don't change the values")
    np.testing.assert_allclose(fn(keys, values, 0.0), 0, atol=1e-15, err_msg="Step 0 writes nothing")
    half = np.asarray(fn(np.array([red, red]), eye[:2], 0.5))
    np.testing.assert_allclose(red @ half, [0.25, 0.5, 0], atol=1e-12, err_msg="With step 0.5, half of (new minus stored) is added at every write")
    rng = np.random.default_rng(0)
    keys, values = rng.normal(size=(9, 5)), rng.normal(size=(9, 4))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    for step in (0.3, 1.0):
        # independent: a write is a linear map, S -> (1 - step k k^T) S + step k v^T, so every write can be followed on its own
        expected = np.zeros((5, 4))
        for s in range(9):
            piece = step * np.outer(keys[s], values[s])
            for later in keys[s + 1:]:
                piece = (np.eye(5) - step * np.outer(later, later)) @ piece
            expected += piece
        np.testing.assert_allclose(fn(keys, values, step), expected, atol=1e-10, err_msg=f"wrong memory for random keys, step {step}")
    print("All tests in `test_delta_memory` passed!")


def test_replace_and_keep(fn):
    import part6_linear_attention_retnet_rwkv.utils as utils

    def stream(latest, old):
        n = len(latest)
        latest, old = np.array(latest), np.array(old)
        return utils.FactStream(np.eye(n), np.eye(16)[latest], np.eye(n), latest, old, latest != old, np.zeros(n, dtype=int))

    # one replaced and three untouched facts, then two replaced and one untouched: the streams don't have the same size
    streams = [stream([1, 2, 3, 4], [5, 2, 3, 4]), stream([6, 7, 8], [0, 1, 8])]
    calls = []

    def scripted(answers):
        answers = iter(answers)

        def write(keys, values):
            calls.append(len(keys))
            return np.eye(16)[next(answers)]

        return write

    for answers, expected in (
        ([[1, 2, 3, 4], [6, 7, 8]], (1.0, 1.0)),
        ([[5, 2, 3, 4], [6, 7, 8]], (2 / 3, 1.0)),  # one old value read, of three replaced facts
        ([[1, 0, 0, 4], [6, 7, 8]], (1.0, 0.5)),  # two of four untouched facts lost
        ([[5, 0, 0, 0], [0, 1, 0]], (0.0, 0.0)),
    ):
        got = fn(scripted(answers), streams)
        assert len(got) == 2, "Return two numbers: (replaced, untouched)"
        np.testing.assert_allclose(got, expected, err_msg="(replaced, untouched) is wrong: score the two kinds of facts apart, against `latest`, and count the facts of all streams together")
    assert len(calls) == 8, "Build one memory per stream"
    random_streams = [utils.fact_stream(12, 16, seed) for seed in range(6)]
    got = fn(lambda keys, values: keys.T @ values, random_streams)
    hits = [(bool(u), int(max(range(16), key=lambda c: sum(float(k @ kw) * v[c] for kw, v in zip(s.keys, s.values)))) == a) for s in random_streams for k, u, a in zip(s.fact_keys, s.updated, s.latest)]
    for value, kind, name in zip(got, (True, False), ("replaced", "untouched")):
        want = np.mean([hit for u, hit in hits if u == kind])
        assert abs(value - want) < 1e-9, f"{name}: got {value:.3f}, expected {want:.3f} for a plain sum"
    print("All tests in `test_replace_and_keep` passed!")


def test_delta_mixer(fn):
    import torch as t

    g = t.Generator().manual_seed(0)
    for seq in (1, 4, 13):
        q, k, v = (t.randn(2, seq, 5, generator=g, dtype=t.float64) for _ in range(3))
        q, k = q / q.norm(dim=-1, keepdim=True), k / k.norm(dim=-1, keepdim=True)
        write = t.rand(2, seq, 1, generator=g, dtype=t.float64)
        out = fn(q, k, v, write)
        assert out.shape == (2, seq, 5), f"Expected shape {(2, seq, 5)}, got {tuple(out.shape)}"
        for b in range(2):
            S = np.zeros((5, 5))
            for i in range(seq):
                key, strength = k[b, i].numpy(), float(write[b, i])
                S = S - strength * np.outer(key, key @ S) + strength * np.outer(key, v[b, i].numpy())
                np.testing.assert_allclose(out[b, i].detach().numpy(), q[b, i].numpy() @ S, atol=1e-9, err_msg=f"position {i} differs from writing one token at a time")
    ones = t.ones(2, 13, 1, dtype=t.float64)
    np.testing.assert_allclose(fn(k, k, v, ones).numpy(), v.numpy(), atol=1e-8, err_msg="With write strength 1, reading the key just written must give its value")
    v2 = v.clone()
    v2[:, -1] += 100
    np.testing.assert_allclose(fn(q, k, v2, write)[:, :-1].numpy(), fn(q, k, v, write)[:, :-1].numpy(), atol=1e-9, err_msg="causal: a later value must not change an earlier read")
    weights, inputs = t.randn(2, 13, 5, generator=g, dtype=t.float64), {"q": q, "k": k, "v": v, "write": write}
    leaves = {name: x.clone().requires_grad_() for name, x in inputs.items()}
    (weights * fn(**leaves)).sum().backward()
    for name, x in inputs.items():
        assert leaves[name].grad is not None, f"The model trains through this function, but no gradient reaches `{name}`"
        nudge = 1e-6 * t.randn(x.shape, generator=g, dtype=t.float64)
        up, down = ((weights * fn(**{**inputs, name: x + sign * nudge})).sum() for sign in (1, -1))
        np.testing.assert_allclose((leaves[name].grad * nudge).sum().item(), ((up - down) / 2).item(), rtol=1e-4, atol=1e-10, err_msg=f"The gradient of `{name}` is wrong: is a part of it detached?")
    print("All tests in `test_delta_mixer` passed!")


def test_transplant_update(fn):
    import torch as t
    import torch.nn.functional as F
    import part6_linear_attention_retnet_rwkv.utils as utils

    class ToyModel:
        """What it writes at a position depends on all values so far, so a transplant at the wrong places shows.

        The logits start from a number that isn't zero, and both this number and the gain of the read depend on the sequence the model is run on.
        So it matters which run is patched. The sign changes from question to question and from write to write.
        The readout is slightly curved, so the effect of one write depends on all the others: leaving them out shows, too.
        """

        weight = t.ones((), dtype=t.float64, requires_grad=True)

        def written(self, batch):
            n_writes = batch.keys.shape[1] - batch.n_facts
            return F.one_hot(batch.values[:, :n_writes], 16).double().cumsum(1) * 0.1

        def mood(self, batch):
            n_writes = batch.keys.shape[1] - batch.n_facts
            return 1 + (batch.values[:, :n_writes] * (t.arange(n_writes) + 1)).sum(1).double() / 50

        def gains(self, batch, n_writes):
            f, s = t.arange(batch.n_facts), t.arange(n_writes)
            sign = 1 - 2 * ((f[:, None] + s[None]) % 2)
            return self.mood(batch)[:, None, None] * sign * (f[:, None] + 1) * (s[None] + 2)

        def __call__(self, batch, written=None):
            written = self.written(batch) if written is None else written
            start = self.mood(batch)[:, None, None] * t.linspace(-2, 3, 16, dtype=t.float64)
            straight = start + self.weight * t.einsum("bfs,bsc->bfc", self.gains(batch, written.shape[1]), written)
            return straight + 0.1 * straight**2

    model, batch = ToyModel(), utils.overwrite_batch(6, 4, seed=3)
    swap = utils.swap_old_value(batch, seed=1)
    before, twin_before = batch.values.clone(), swap.batch.values.clone()
    change = fn(model, batch, swap)
    assert tuple(change.shape) == (6, 4, 16), f"Expected one number per question and value, shape (6, 4, 16), got {tuple(change.shape)}"
    assert not change.requires_grad, "The result still carries gradients, and the next cells can't turn it into numpy. Keep the line `@t.no_grad()` above the function"
    donor, original = model.written(swap.batch), model.written(batch)
    gains, mood = model.gains(batch, original.shape[1]), model.mood(batch)
    for b in range(6):
        position = int(swap.update[b])
        for f in range(4):
            before_patch = mood[b] * t.linspace(-2, 3, 16, dtype=t.float64) + sum(gains[b, f, s] * original[b, s] for s in range(original.shape[1]))
            after_patch = before_patch + gains[b, f, position] * (donor[b, position] - original[b, position])
            expected = (after_patch + 0.1 * after_patch**2) - (before_patch + 0.1 * before_patch**2)
            np.testing.assert_allclose(
                change[b, f].numpy(), expected.numpy(), atol=1e-9,
                err_msg="Wrong change. Run the ORIGINAL batch with the twin's vector at swap.update and its own vectors everywhere else, and subtract the original run without a transplant. Keep the sign.",
            )
    assert t.equal(batch.values, before) and t.equal(swap.batch.values, twin_before), "Don't change the batches"
    print("All tests in `test_transplant_update` passed!")
