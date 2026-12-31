"""One-thread CPU checks. CUDA calls are substituted only for the profiler unit test."""
from contextlib import nullcontext
from unittest import TestCase, main
from unittest.mock import patch

import torch
from torch.nn import functional as F

import budget_tools as bt


class TestBudget(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grouped_against_explicit_heads(self):
        net, x, _, valid, _, _ = bt.fixture()
        s = bt.TINY
        trace = {}
        scores = net(x, valid, trace)
        h = net.inlet(x)
        for i, block in enumerate(net.blocks):
            q, k, v = block.qkv(block.norm(h)).split((s.width,s.kv*s.head,s.kv*s.head),-1)
            heads = lambda t: t.reshape(len(x),x.shape[1],-1,s.head).transpose(1,2)
            expand = lambda t: heads(t).repeat_interleave(s.queries//s.kv,dim=1)
            expected = torch.zeros_like(h)
            for b in range(len(x)):
                keep = valid[b]
                qa = heads(q)[b,:,keep,:]
                ka, va = (expand(t)[b,:,keep,:] for t in (k,v))
                z = F.scaled_dot_product_attention(qa,ka,va,is_causal=True,dropout_p=0.)
                expected[b,keep] = h[b,keep] + block.mix(z.transpose(0,1).reshape(-1,s.width))
            torch.testing.assert_close(trace["residual"][i],expected)
            h = expected
        torch.testing.assert_close(scores,net.head(net.norm(h)))
        self.assertEqual(scores.nbytes,22_776)
        for name,nbytes in {"kv":29_952,"maps":73_008,"residual":44_928}.items():
            self.assertEqual(sum(t.untyped_storage().nbytes() for t in trace[name]),nbytes)

    def test_fused_alias_and_causality(self):
        net,x,d,valid,where,_ = bt.fixture()
        traces = {}
        original = net(x,valid,traces,copy_kv=False)
        changed = net(d,valid)
        stores = {t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in traces["kv"]}
        self.assertEqual(len(stores),bt.TINY.layers)
        self.assertEqual(sum(stores.values()),74_880)
        torch.testing.assert_close(original,net(x,valid))
        for b,p in enumerate(where):
            torch.testing.assert_close(original[b,:p],changed[b,:p])
        with self.assertRaises(ValueError):
            net(x,valid,traces)
        with self.assertRaises(ValueError):
            bt.Shape(1,5,3,7,9)

    def test_intervention_cleanup(self):
        net,x,d,valid,where,_ = bt.fixture()
        rows = net.inlet(d)[torch.arange(len(x)),where]
        natural = net(x,valid)
        with self.assertRaisesRegex(RuntimeError,"abort"):
            with bt.replace_at(net.inlet,where,rows):
                torch.testing.assert_close(net(x,valid),net(d,valid))
                raise RuntimeError("abort")
        torch.testing.assert_close(net(x,valid),natural)
        with self.assertRaises(ValueError):
            with bt.replace_at(net.inlet,where-10,rows):
                net(x,valid)
        torch.testing.assert_close(net(x,valid),natural)

    def test_profiler_accounting_with_simulated_cuda(self):
        # This checks call order and reporting only. No GPU operation is executed.
        oom = torch.cuda.OutOfMemoryError
        events = []
        with patch.object(bt.torch,"cuda") as gpu:
            gpu.OutOfMemoryError = oom
            gpu.is_available.return_value = True
            gpu.device.return_value = nullcontext()
            gpu.synchronize.side_effect = lambda _: events.append("sync")
            gpu.reset_peak_memory_stats.side_effect = lambda _: events.append("reset")
            gpu.mem_get_info.return_value = (800,1_000)
            gpu.memory_allocated.return_value = 120
            gpu.memory_reserved.return_value = 180
            gpu.max_memory_allocated.return_value = 245
            gpu.max_memory_reserved.return_value = 260
            record = bt.profile_cuda(lambda: events.append("step"),warmup=2,repeats=3)
            self.assertEqual(events,["step","step","sync","reset","step","step","step","sync"])
            self.assertEqual(record["peak_above_baseline"],125)
            self.assertEqual(record["peak_reserved"],260)
            self.assertEqual(record["warm_free"],800)
            def fail():
                raise oom("simulated failure")
            with self.assertRaises(oom) as captured:
                bt.profile_cuda(fail)
            self.assertIn("allocated=120",captured.exception.__notes__[0])
            with self.assertRaises(ValueError):
                bt.profile_cuda(lambda: None,warmup=0)
            gpu.is_available.return_value = False
            with self.assertRaises(RuntimeError):
                bt.profile_cuda(lambda: None)


if __name__ == "__main__":
    main()
