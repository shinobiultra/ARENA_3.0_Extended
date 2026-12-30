"""Independent CPU fixtures; student functions are passed explicitly."""
import numpy as np
import json
import itertools

def test_positive_features(fn):
    x=np.array([[-2.,0.,3.]])
    y=fn(x)
    np.testing.assert_allclose(y,[[np.exp(-2),1,4]])
    assert np.all(y>0) and np.array_equal(x,[[-2,0,3]])
    assert np.isfinite(fn(np.array([1000.]))).all()
    print("All tests in test_positive_features passed!")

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

def test_causal_softmax_attention(fn):
    q=np.zeros((3,2));k=np.ones((3,2));v=np.array([[1.],[3.],[8.]])
    np.testing.assert_allclose(fn(q,k,v),[[1],[2],[4]])
    np.testing.assert_allclose(fn(np.ones((2,1))*1000,np.ones((2,1)),np.array([[2.],[4.]])),[[2],[3]])
    try:fn(q,k,v,0)
    except ValueError:pass
    else:raise AssertionError("Reject zero temperature")
    print("All tests in test_causal_softmax_attention passed!")

def test_retention_parallel(fn):
    q=np.ones((3,1));v=np.array([[1.],[2.],[4.]])
    np.testing.assert_allclose(fn(q,q,v,.5),[[1],[2.5],[5.25]])
    np.testing.assert_allclose(fn(q,q,v,0),v)
    np.testing.assert_allclose(fn(q,q,v,1),[[1],[3],[7]])
    try:fn(q,q,v,1.1)
    except ValueError:pass
    else:raise AssertionError("Invalid decay")
    print("All tests in test_retention_parallel passed!")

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

def test_decay_horizon(fn):
    out=fn(np.array([0.,.5,1.]),.125)
    np.testing.assert_allclose(out[:2],[1,3]);assert np.isinf(out[2])
    for g,h in zip([.2,.7,.95],fn(np.array([.2,.7,.95]))):
        assert g**h<=.01+1e-14 and g**(h-1)>.01-1e-14
    print("All tests in test_decay_horizon passed!")

def test_time_mix(fn):
    x=np.array([[1.,2.],[3.,4.],[5.,6.]])
    np.testing.assert_allclose(fn(x,1),x)
    np.testing.assert_allclose(fn(x,0),[[0,0],[1,2],[3,4]])
    np.testing.assert_allclose(fn(x,np.array([.25,.75]))[0],[.25,1.5])
    print("All tests in test_time_mix passed!")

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

def test_rwkv_channel_mix(fn):
    x=np.array([[-2.,3.],[1.,-1.]])
    np.testing.assert_allclose(fn(x,x,np.eye(2),np.eye(2),np.zeros((2,2))),[[0,4.5],[.5,0]])
    np.testing.assert_allclose(fn(x,x,np.eye(2),np.zeros((2,2)),np.eye(2)),0)
    print("All tests in test_rwkv_channel_mix passed!")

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
    print("All tests in test_rwkv_block passed!")

# ---------------------------------------------------------------- RWKV checkpoint bridge and Part 5

def test_load_rwkv4_block(fn):
    import torch as t
    g=t.Generator().manual_seed(0);d,h=3,5
    def rnd(*shape):return t.randn(*shape,generator=g)
    prefix="rwkv.blocks.2."
    sd={prefix+"attention.time_decay":rnd(d),prefix+"attention.time_first":rnd(d),
        prefix+"ln1.weight":rnd(d),prefix+"ln1.bias":rnd(d),prefix+"ln2.weight":rnd(d),prefix+"ln2.bias":rnd(d)}
    for name in ["attention.time_mix_key","attention.time_mix_value","attention.time_mix_receptance","feed_forward.time_mix_key","feed_forward.time_mix_receptance"]:
        sd[prefix+name]=rnd(1,1,d)
    for name in ["attention.key","attention.value","attention.receptance","attention.output"]:sd[prefix+name+".weight"]=rnd(d,d)
    sd[prefix+"feed_forward.key.weight"]=rnd(h,d);sd[prefix+"feed_forward.value.weight"]=rnd(d,h);sd[prefix+"feed_forward.receptance.weight"]=rnd(d,d)
    w=fn(sd,2)
    for key in ["mix_k","mix_v","mix_r","mix_ck","mix_cr","decay","bonus","ln1_w","ln1_b","ln2_w","ln2_b"]:
        assert key in w and np.shape(w[key])==(d,),f"{key} should have shape ({d},), got {np.shape(w.get(key))}"
    assert np.asarray(w["decay"]).dtype==np.float64,"return float64 NumPy arrays"
    np.testing.assert_allclose(w["decay"],np.exp(-np.exp(sd[prefix+"attention.time_decay"].double().numpy())))
    assert np.all((w["decay"]>0)&(w["decay"]<1))
    np.testing.assert_allclose(w["mix_k"],sd[prefix+"attention.time_mix_key"].double().numpy().reshape(-1))
    # A Linear layer computes x @ W.T, and rwkv_block computes x @ W: the matrices must come back transposed.
    x=rnd(4,d).double().numpy()
    np.testing.assert_allclose(x@w["K"],(x@sd[prefix+"attention.key.weight"].double().numpy().T))
    np.testing.assert_allclose(w["O"],sd[prefix+"attention.output.weight"].double().numpy().T)
    assert w["CK"].shape==(d,h) and w["CV"].shape==(h,d) and w["CR"].shape==(d,d),"channel-mix matrices should be (model,hidden), (hidden,model), (model,model)"
    np.testing.assert_allclose(w["CV"],sd[prefix+"feed_forward.value.weight"].double().numpy().T)
    np.testing.assert_allclose(w["bonus"],sd[prefix+"attention.time_first"].double().numpy())
    np.testing.assert_allclose(w["ln2_b"],sd[prefix+"ln2.bias"].double().numpy())
    print("All tests in test_load_rwkv4_block passed!")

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

def test_mqar_batch(fn):
    import torch as t
    from chapter5_modern_architectures.exercises.part6_linear_attention_retnet_rwkv import utils
    for n_pairs in (1,4,16):
        b=fn(32,n_pairs,seed=3)
        assert b.keys.shape==b.values.shape==b.answers.shape==(32,2*n_pairs),f"shapes should be (batch, 2*n_pairs), got {tuple(b.keys.shape)}"
        assert (b.keys[:,:n_pairs].sort(-1).values.diff(dim=-1)>0).all(),"the keys written in one sequence must be distinct"
        assert b.keys.max()<utils.N_KEYS and b.keys.min()>=0
        assert b.values[:,:n_pairs].max()<utils.N_VALUES and b.values[:,:n_pairs].min()>=0
        assert (b.values[:,n_pairs:]==utils.N_VALUES).all(),"a query shows the '?' value"
        assert (b.answers[:,:n_pairs]==-100).all(),"write positions have no answer"
        for row in range(32):
            written=dict(zip(b.keys[row,:n_pairs].tolist(),b.values[row,:n_pairs].tolist()))
            queried=b.keys[row,n_pairs:].tolist()
            assert sorted(queried)==sorted(written),"every stored key is queried exactly once"
            assert [written[k] for k in queried]==b.answers[row,n_pairs:].tolist(),"the answer to a query is the value written under that key"
    a,b2,c=fn(8,4,seed=1),fn(8,4,seed=1),fn(8,4,seed=2)
    assert t.equal(a.keys,b2.keys) and t.equal(a.answers,b2.answers),"the same seed must give the same batch"
    assert not t.equal(a.keys,c.keys),"different seeds must give different batches"
    big=fn(2000,4,seed=0)
    assert abs(big.values[:,:4].float().mean()-(utils.N_VALUES-1)/2)<.5,"values should be uniform"
    print("All tests in test_mqar_batch passed!")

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
    print("All tests in test_recall_vs_pairs passed!")


# ---------------------------------------------------------------- Part 6: replace one fact, keep the rest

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

    streams = [stream([1, 2, 3, 4], [5, 2, 3, 4]), stream([6, 7, 8, 9], [0, 7, 8, 9])]  # one replaced fact and three untouched ones each
    calls = []

    def scripted(answers):
        answers = iter(answers)

        def write(keys, values):
            calls.append(len(keys))
            return np.eye(16)[next(answers)]

        return write

    for answers, expected in (
        ([[1, 2, 3, 4], [6, 7, 8, 9]], (1.0, 1.0)),
        ([[5, 2, 3, 4], [6, 7, 8, 9]], (0.5, 1.0)),  # one old value read
        ([[1, 0, 0, 4], [6, 7, 8, 0]], (1.0, 0.5)),  # three of six untouched facts lost
        ([[5, 0, 0, 0], [0, 0, 0, 0]], (0.0, 0.0)),
    ):
        got = fn(scripted(answers), streams)
        assert len(got) == 2, "Return two numbers: (replaced, untouched)"
        np.testing.assert_allclose(got, expected, err_msg="(replaced, untouched) is wrong: score the two kinds of facts apart, against `latest`")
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
    leaf = v.clone().requires_grad_()
    fn(q, k, leaf, write).sum().backward()
    assert leaf.grad is not None and bool(t.isfinite(leaf.grad).all()), "The model trains through this function: keep it differentiable"
    print("All tests in `test_delta_mixer` passed!")


def test_transplant_update(fn):
    import torch as t
    import torch.nn.functional as F
    import part6_linear_attention_retnet_rwkv.utils as utils

    class ToyModel:
        """What it writes at a position depends on all values so far, so a transplant at the wrong places shows. Question f reads write s with weight (f + 1) * (s + 2)."""

        def written(self, batch):
            n_writes = batch.keys.shape[1] - batch.n_facts
            return F.one_hot(batch.values[:, :n_writes], 16).double().cumsum(1) * 0.1

        def __call__(self, batch, written=None):
            written = self.written(batch) if written is None else written
            f, s = t.arange(batch.n_facts).double() + 1, t.arange(written.shape[1]).double() + 2
            return t.einsum("f,s,bsc->bfc", f, s, written)

    model, batch = ToyModel(), utils.overwrite_batch(6, 4, seed=3)
    swap = utils.swap_old_value(batch, seed=1)
    before = batch.values.clone()
    change = fn(model, batch, swap)
    assert tuple(change.shape) == (6, 4), f"Expected one number per question, shape (6, 4), got {tuple(change.shape)}"
    for b in range(6):
        position, value = int(swap.update[b]), int(swap.other_old[b])
        # the twin has written the other old value once before the update, the original never did
        moved = float(model.written(swap.batch)[b, position, value] - model.written(batch)[b, position, value])
        for f in range(4):
            assert abs(float(change[b, f]) - (f + 1) * (position + 2) * moved) < 1e-9, (
                "Wrong change: patch the ORIGINAL run, only at swap.update, and return the logit of swap.other_old (patched minus unpatched)"
            )
    assert t.equal(batch.values, before), "Don't change the batch"
    print("All tests in `test_transplant_update` passed!")
