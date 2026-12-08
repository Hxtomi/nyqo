import copy, inspect, itertools, json, unittest
import torch
import torch.nn.functional as F
import pool, trainer
from trainer import (
    RANK, ALPHA, DEFAULT_BETA_KL_B0, DEFAULT_SFT_LR, DEFAULT_SFT_WEIGHT_DECAY,
    MixedLoRA, FrozenFP32Head, disabled,
    numerator, numerator_dual, group_step, groups, generate_batch, rl_group_step, export_checks,
)
from verifiers import ABSTAIN, parse, tool_reward, instruction, code_check, values_equal, score_row

torch.set_num_threads(2)


class ToyCausalModel(torch.nn.Module):
    """Tiny causal attention+conv-free test model respecting attention_mask for
    exact unit verification of right-padded microbatching, dual-KL RL, & generation.
    """
    def __init__(self, vocab=32, dim=8, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.q = MixedLoRA(torch.nn.Linear(dim, dim, bias=False), rank=rank, alpha=alpha)
        self.k = torch.nn.Linear(dim, dim, bias=False)
        self.v = torch.nn.Linear(dim, dim, bias=False)
        self.head = torch.nn.Linear(dim, vocab, bias=False)
        for m in (self.emb, self.k, self.v, self.head):
            for p in m.parameters():
                p.requires_grad_(False)
        self.model = self
        self.last_gen_kwargs = None

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.emb(input_ids)
        b, t, d = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        s = (q @ k.transpose(-1, -2)) / (d ** .5)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        s = s.masked_fill(causal[None, :, :], -1e9)
        if attention_mask is not None:
            s = s.masked_fill((attention_mask == 0)[:, None, :], -1e9)
        out = s.softmax(-1) @ v

        class Out:
            pass
        o = Out()
        o.last_hidden_state = out
        return o

    def get_output_embeddings(self):
        return self.head

    def generate(self, input_ids, attention_mask=None, do_sample=False, max_new_tokens=6, eos_token_id=7, pad_token_id=0, **kw):
        self.last_gen_kwargs = dict(do_sample=do_sample, **kw)
        x = input_ids.clone()
        am = attention_mask.clone() if attention_mask is not None else torch.ones_like(x)
        done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for _ in range(max_new_tokens):
            logits = self.head(self.forward(x, am).last_hidden_state[:, -1])
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_token_id), nxt)
            done = done | (nxt == eos_token_id)
            x = torch.cat([x, nxt[:, None]], 1)
            am = torch.cat([am, (~done).long()[:, None]], 1)
        return x


class Checks(unittest.TestCase):
    def test_streamed_dense_forward_and_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(91)
            h = torch.randn(7, 12, dtype=dtype, requires_grad=True)
            ref = torch.randn(7, 12, dtype=dtype)
            w = torch.randn(37, 12, dtype=dtype)
            y = torch.tensor([1, 2, 3, 0, 36, 8, 11])
            cw = torch.tensor([1., 1., 1., 1., -.5, 0., 1.])
            kw = torch.ones(7) * .12
            n, ce, kl = numerator(h, ref, w, y, chunk=8, ce_weights=cw, kl_weights=kw)
            (n / 7).backward()
            g = h.grad.clone()
            h2 = h.detach().clone().requires_grad_()
            p = (h2.float() @ w.float().T).log_softmax(-1)
            q = (ref.float() @ w.float().T).log_softmax(-1)
            dense = ((cw * (-p[torch.arange(7), y])).sum() + (kw * (q.exp() * (q - p)).sum(-1)).sum()) / 7
            dense.backward()
            self.assertLess(abs(float((n / 7 - dense).detach())), 2e-5)
            self.assertTrue(torch.allclose(g, h2.grad, atol=.002 if dtype == torch.bfloat16 else 2e-6, rtol=.002 if dtype == torch.bfloat16 else 1e-5))

    def test_streamed_dual_dense_forward_and_gradient(self):
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(107)
            h = torch.randn(7, 12, dtype=dtype, requires_grad=True)
            ref_sft = torch.randn(7, 12, dtype=dtype)
            ref_b0 = torch.randn(7, 12, dtype=dtype)
            w = torch.randn(37, 12, dtype=dtype)
            y = torch.tensor([1, 2, 3, 0, 36, 8, 11])
            cw = torch.tensor([0.5, -0.5, 0.25, -0.25, 0.0, 0.75, -0.75])
            kw_sft = torch.full((7,), 0.10)
            kw_b0 = torch.full((7,), 0.04)
            tot, ce, kl_s, kl_b = numerator_dual(h, ref_sft, ref_b0, w, y, cw, kw_sft, kw_b0, chunk=8)
            (tot / 7).backward()
            g = h.grad.clone()
            h2 = h.detach().clone().requires_grad_()
            p = (h2.float() @ w.float().T).log_softmax(-1)
            qs = (ref_sft.float() @ w.float().T).log_softmax(-1)
            qb = (ref_b0.float() @ w.float().T).log_softmax(-1)
            dense_ce = (cw * (-p[torch.arange(7), y])).sum()
            dense_ks = (kw_sft * (qs.exp() * (qs - p)).sum(-1)).sum()
            dense_kb = (kw_b0 * (qb.exp() * (qb - p)).sum(-1)).sum()
            dense = (dense_ce + dense_ks + dense_kb) / 7
            dense.backward()
            self.assertLess(abs(float((tot / 7 - dense).detach())), 2e-5)
            self.assertLess(abs(float((ce - dense_ce).detach())), 5e-5)
            self.assertLess(abs(float((kl_s - dense_ks).detach())), 5e-5)
            self.assertLess(abs(float((kl_b - dense_kb).detach())), 5e-5)
            self.assertTrue(torch.allclose(g, h2.grad, atol=.002 if dtype == torch.bfloat16 else 2e-6, rtol=.002 if dtype == torch.bfloat16 else 1e-5))

        torch.manual_seed(113)
        h = torch.randn(5, 10, requires_grad=True)
        r1 = torch.randn(5, 10)
        r2 = torch.randn(5, 10)
        w = torch.randn(23, 10)
        y = torch.tensor([0, 4, 9, 17, 22])
        cw = torch.tensor([1., -1., 0., .5, -.5])
        kw = torch.full((5,), .10)
        n1, ce1, kl1 = numerator(h, r1, w, y, chunk=7, ce_weights=cw, kl_weights=kw)
        n1.backward()
        g1 = h.grad.clone()
        h2 = h.detach().clone().requires_grad_()
        n2, ce2, ks2, kb2 = numerator_dual(h2, r1, r2, w, y, cw, kw, torch.zeros(5), chunk=7)
        n2.backward()
        self.assertLess(abs(float((n1 - n2).detach())), 1e-5)
        self.assertEqual(float(kb2), 0.0)
        self.assertTrue(torch.allclose(g1, h2.grad, atol=2e-6, rtol=1e-5))

    def test_token_accumulation_partition_invariance(self):
        torch.manual_seed(73)
        w = torch.randn(41, 9)
        ref = torch.randn(11, 9)
        ys = torch.arange(11)
        h = torch.randn(11, 9, requires_grad=True)
        n, _, _ = numerator(h, ref, w, ys, beta=0.12, chunk=7)
        (n / 11).backward()
        expected = h.grad.clone()
        h2 = h.detach().clone().requires_grad_()
        for a, b in [(0, 2), (2, 3), (3, 11)]:
            n, _, _ = numerator(h2[a:b], ref[a:b], w, ys[a:b], beta=0.12, chunk=13)
            (n / 11).backward()
        self.assertTrue(torch.allclose(expected, h2.grad, atol=3e-6, rtol=1e-5))

    def test_rank8_alpha4_mixed_lora_and_v6_3_defaults_and_beta_kl_scaling(self):
        self.assertEqual(RANK, 8)
        self.assertEqual(ALPHA, 4)
        self.assertEqual(DEFAULT_BETA_KL_B0, 0.12)
        self.assertEqual(DEFAULT_SFT_LR, 6e-5)
        self.assertEqual(DEFAULT_SFT_WEIGHT_DECAY, 0.80)
        self.assertEqual(inspect.signature(trainer.train).parameters['lr'].default, 6e-5)
        self.assertEqual(inspect.signature(trainer.train).parameters['beta_kl_b0'].default, 0.12)
        self.assertEqual(inspect.signature(trainer.train).parameters['weight_decay'].default, 0.80)
        self.assertEqual(inspect.signature(trainer.group_step).parameters['beta_kl_b0'].default, 0.12)

        # Verify group_step passes beta_kl_b0 explicitly, logs weight_decay, and scales retention_numerator linearly.
        torch.manual_seed(20261211)
        m1 = ToyCausalModel()
        m1.q.B.data.normal_(std=.15)
        m2 = copy.deepcopy(m1)
        m0 = copy.deepcopy(m1)
        rows = [
            {'id': 't1', 'kind': 'tool', 'input_ids': [1, 2, 3], 'target_ids': [4, 5, 6, 7]},
            {'id': 'r1', 'kind': 'replay', 'input_ids': [1, 8], 'target_ids': [9, 10, 7]},
        ]
        o1 = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.80, foreach=False)
        o2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.80, foreach=False)
        o0 = torch.optim.AdamW([p for p in m0.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0, foreach=False)
        z1 = group_step(m1, [m1.q], o1, rows, device='cpu', chunk=8, normalization_tokens=16, microbatch_size=2)
        z2 = group_step(m2, [m2.q], o2, rows, device='cpu', chunk=8, normalization_tokens=16, microbatch_size=2, beta_kl_b0=0.24)
        z0 = group_step(m0, [m0.q], o0, rows, device='cpu', chunk=8, normalization_tokens=16, microbatch_size=2, beta_kl_b0=0.0)
        self.assertEqual(z1['beta_kl_b0'], 0.12)
        self.assertEqual(z1['weight_decay'], 0.80)
        self.assertEqual(z2['beta_kl_b0'], 0.24)
        self.assertEqual(z0['beta_kl_b0'], 0.0)
        self.assertEqual(z0['weight_decay'], 0.0)
        self.assertGreater(z1['retention_numerator'], 0.0)
        self.assertEqual(z0['retention_numerator'], 0.0)
        self.assertAlmostEqual(z2['retention_numerator'] / z1['retention_numerator'], 2.0, places=5)
        self.assertAlmostEqual(z1['ce_numerator'], z2['ce_numerator'], places=5)

        base = torch.nn.Linear(16, 12, bias=False, dtype=torch.bfloat16)
        q = MixedLoRA(base)
        q.B.data.normal_(std=.01)
        self.assertEqual(q.rank, 8)
        self.assertEqual(q.alpha, 4)
        self.assertEqual(q.scale, 0.5)
        self.assertEqual(tuple(q.A.shape), (8, 16))
        self.assertEqual(tuple(q.B.shape), (12, 8))
        self.assertEqual(q.A.numel() + q.B.numel(), 8 * (16 + 12))
        self.assertEqual(q.A.dtype, torch.float32)
        self.assertEqual(q.B.dtype, torch.float32)
        x = torch.randn(3, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            with disabled([q]):
                out_dis = q(x)
            out_base = base(x)
        self.assertTrue(torch.equal(out_dis, out_base))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = q(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        out.float().square().mean().backward()
        self.assertEqual(q.A.grad.dtype, torch.float32)
        self.assertTrue(torch.isfinite(q.B.grad).all())
        self.assertFalse(q.base.weight.requires_grad)

    def test_fp32_merge(self):
        q = MixedLoRA(torch.nn.Linear(17, 13, bias=False))
        q.B.data.normal_(std=.01)
        x = torch.randn(4, 17)
        self.assertEqual(q.scale, 0.5)
        with torch.no_grad():
            before = q(x)
            merged = F.linear(x, q.base.weight + q.scale * (q.B @ q.A))
        self.assertLess(float((before - merged).abs().max()), 1e-5)

    def test_export_checks_extra_fp32_rows(self):
        class NestedToy(torch.nn.Module):
            def __init__(self, vocab=32, dim=8):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.emb = torch.nn.Embedding(vocab, dim, dtype=torch.bfloat16)
                self.model.q = MixedLoRA(torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16))
                self.model.k = torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
                self.model.v = torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
                self.head = FrozenFP32Head(torch.nn.Linear(dim, vocab, bias=False, dtype=torch.bfloat16), chunk=16)
                for mod in (self.model.emb, self.model.k, self.model.v):
                    for p in mod.parameters():
                        p.requires_grad_(False)
                self.seen = []
                outer = self

                def fwd(input_ids, attention_mask=None, use_cache=False):
                    outer.seen.append((outer.model.k.weight.dtype, int(input_ids.shape[1])))
                    x = outer.model.emb(input_ids)
                    b, t, d = x.shape
                    q = outer.model.q(x)
                    k = outer.model.k(x)
                    v = outer.model.v(x)
                    s = (q @ k.transpose(-1, -2)) / (d ** .5)
                    causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
                    s = s.masked_fill(causal[None, :, :], -1e4)
                    if attention_mask is not None:
                        s = s.masked_fill((attention_mask == 0)[:, None, :], -1e4)
                    out = s.softmax(-1) @ v

                    class Out:
                        pass
                    o = Out()
                    o.last_hidden_state = out
                    return o
                self.model.forward = fwd

            def get_output_embeddings(self):
                return self.head

        base_rows = [
            {'id': 'b1', 'input_ids': [1, 2, 3], 'target_ids': [4, 5, 7]},
            {'id': 'b2', 'input_ids': [1, 6, 8, 9], 'target_ids': [10, 11, 12, 7]},
        ]
        extra_row = {'id': 'ex1', 'input_ids': [1, 2, 3, 4, 5, 6], 'target_ids': [8, 9, 10, 11, 7]}
        expected_keys = {
            'bf16_batch_logit_max_abs', 'bf16_batch_kl_max', 'bf16_logit_max_abs',
            'bf16_target_nll_max_abs', 'bf16_kl_max', 'fp32_batch_logit_max_abs',
            'fp32_trunc_logit_max_abs', 'fp32_logit_max_abs', 'fp32_target_nll_max_abs',
        }

        torch.manual_seed(20261209)
        m1 = NestedToy()
        m1.model.q.B.data.normal_(std=.01)
        r1 = export_checks(m1, base_rows, 'cpu', check_bf16=True)
        self.assertEqual(set(r1), expected_keys)
        self.assertLessEqual(r1['fp32_batch_logit_max_abs'], 1e-4)
        self.assertLessEqual(r1['fp32_trunc_logit_max_abs'], 1e-3)
        self.assertLessEqual(r1['fp32_logit_max_abs'], 1e-4)
        self.assertLessEqual(r1['fp32_target_nll_max_abs'], 1e-4)

        torch.manual_seed(20261209)
        m2 = NestedToy()
        m2.model.q.B.data.normal_(std=.01)
        r2 = export_checks(m2, base_rows, 'cpu', check_bf16=True, extra_fp32_rows=[extra_row])
        self.assertEqual(set(r2), expected_keys)
        self.assertEqual(r2['bf16_target_nll_max_abs'], r1['bf16_target_nll_max_abs'])
        bf16_lens = {l for dt, l in m2.seen if dt == torch.bfloat16}
        fp32_lens = {l for dt, l in m2.seen if dt == torch.float32}
        self.assertNotIn(11, bf16_lens)
        self.assertIn(11, fp32_lens)

    def test_autocast_head_stays_fp32(self):
        h = torch.randn(3, 8, requires_grad=True)
        r = torch.randn(3, 8)
        w = torch.randn(31, 8)
        y = torch.arange(3)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            n, ce, kl = numerator(h, r, w, y, beta=0.12, chunk=7)
        self.assertEqual(n.dtype, torch.float32)
        n.backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        head = FrozenFP32Head(torch.nn.Linear(8, 31, bias=False, dtype=torch.bfloat16), chunk=7)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = head(h.detach().bfloat16())
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.allclose(out, F.linear(h.detach().bfloat16().float(), head.weight.float()), atol=1e-6))

    def test_reinforce_gradient_sign_and_zero_ref_kl(self):
        torch.manual_seed(42)
        w = torch.randn(29, 8)
        h0 = torch.randn(4, 8)
        y = torch.tensor([3, 7, 11, 15])
        _, ce0, kl0 = numerator(h0.clone().requires_grad_(), h0.detach(), w, y, chunk=9, ce_weights=torch.zeros(4), kl_weights=torch.ones(4) * .02)
        self.assertLess(abs(float(kl0)), 1e-6)
        self.assertEqual(float(ce0), 0.)

        def step_lp(reward):
            h = h0.clone().requires_grad_()
            n, _, _ = numerator(h, h0.detach(), w, y, chunk=9, ce_weights=torch.full((4,), reward / 4), kl_weights=torch.zeros(4))
            n.backward()
            before = (h0 @ w.T).log_softmax(-1)[torch.arange(4), y].sum().item()
            after = ((h0 - 0.05 * h.grad) @ w.T).log_softmax(-1)[torch.arange(4), y].sum().item()
            return after - before
        self.assertGreater(step_lp(1.0), 0.)
        self.assertLess(step_lp(-1.5), 0.)

    def test_padded_microbatch_exact_equivalence_to_batch1(self):
        torch.manual_seed(17)
        m1 = ToyCausalModel()
        m1.q.B.data.normal_(std=.05)
        m4 = copy.deepcopy(m1)
        rows = [
            {'id': 't1', 'kind': 'tool', 'input_ids': [1, 2, 3], 'target_ids': [4, 5, 6, 8, 9, 7]},
            {'id': 'r1', 'kind': 'replay', 'input_ids': [1, 10], 'target_ids': [11, 7]},
            {'id': 't2', 'kind': 'tool', 'input_ids': [1, 12, 13, 14, 15], 'target_ids': [16, 17, 18, 7]},
            {'id': 'r2', 'kind': 'replay', 'input_ids': [1, 19, 20], 'target_ids': [21, 22, 7]},
        ]
        self.assertEqual(len(list(groups(rows, token_budget=20))), 1)
        o1 = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=1e-2, foreach=False)
        o4 = torch.optim.AdamW([p for p in m4.parameters() if p.requires_grad], lr=1e-2, foreach=False)
        z1 = group_step(m1, [m1.q], o1, rows, device='cpu', chunk=8, normalization_tokens=20, microbatch_size=1)
        z4 = group_step(m4, [m4.q], o4, rows, device='cpu', chunk=16, normalization_tokens=20, microbatch_size=4)
        self.assertEqual(z1['target_tokens'], z4['target_tokens'])
        self.assertEqual(z1['beta_kl_b0'], 0.12)
        self.assertEqual(z4['beta_kl_b0'], 0.12)
        self.assertEqual(z4['microbatches'], 1)
        self.assertEqual(z1['microbatches'], 4)
        self.assertAlmostEqual(z1['loss'], z4['loss'], places=5)
        for p1, p4 in zip([p for p in m1.parameters() if p.requires_grad], [p for p in m4.parameters() if p.requires_grad]):
            self.assertTrue(torch.allclose(p1.detach(), p4.detach(), atol=2e-6, rtol=1e-5))

    def test_generate_batch_sampling_defaults_and_greedy_none(self):
        torch.manual_seed(29)
        m = ToyCausalModel()
        m.q.B.data.normal_(std=.05)

        class DummyTok:
            def decode(self, ids, skip_special_tokens=False):
                return ','.join(map(str, ids))
        tok = DummyTok()
        rows = [{'id': 'a', 'input_ids': [1, 2]}, {'id': 'b', 'input_ids': [1, 3, 4, 5, 6]}, {'id': 'c', 'input_ids': [1, 8, 9]}]
        batched = generate_batch(m, rows, tok, 'cpu', max_new_tokens=6, do_sample=False)
        self.assertIsNone(m.last_gen_kwargs['temperature'])
        self.assertIsNone(m.last_gen_kwargs['top_p'])
        self.assertIsNone(m.last_gen_kwargs['top_k'])
        singles = [generate_batch(m, [r], tok, 'cpu', max_new_tokens=6, do_sample=False)[0] for r in rows]
        self.assertEqual(batched, singles)
        generate_batch(m, rows[:2], tok, 'cpu', max_new_tokens=4, do_sample=True, seed=7)
        self.assertTrue(m.last_gen_kwargs['do_sample'])
        self.assertEqual(m.last_gen_kwargs['temperature'], 0.7)
        self.assertEqual(m.last_gen_kwargs['top_p'], 0.95)
        self.assertEqual(m.last_gen_kwargs['top_k'], 0)

        class EosStub:
            def generate(self, **kw):
                return torch.cat([kw['input_ids'], torch.tensor([[11, 7, 0, 0], [12, 13, 14, 15]])], 1)
        out = generate_batch(EosStub(), rows[:2], tok, 'cpu', max_new_tokens=4, do_sample=False)
        self.assertEqual(out[0], ([11, 7], '11', False))
        self.assertEqual(out[1], ([12, 13, 14, 15], '12,13,14,15', True))

    def test_rl_group_step_defaults_dual_kl_and_centered_advantage(self):
        sig = inspect.signature(rl_group_step)
        self.assertEqual(sig.parameters['beta_sft'].default, 0.10)
        self.assertEqual(sig.parameters['beta_b0'].default, 0.04)
        self.assertEqual(sig.parameters['temperature'].default, 0.7)
        self.assertEqual(sig.parameters['top_p'].default, 0.95)
        self.assertEqual(sig.parameters['top_k'].default, 0)

        class FixedGenToy(ToyCausalModel):
            def __init__(self, gen_seqs):
                super().__init__()
                self._gen_seqs = gen_seqs

            def generate(self, input_ids, attention_mask=None, **kw):
                self.last_gen_kwargs = dict(kw)
                return torch.cat([input_ids, torch.tensor(self._gen_seqs, dtype=torch.long, device=input_ids.device)], 1)

        class MapTok:
            def __init__(self, mapping):
                self.m = mapping

            def decode(self, ids, skip_special_tokens=False):
                return self.m[tuple(ids)]

        torch.manual_seed(51)
        m0 = FixedGenToy([[11, 7, 0], [12, 7, 0]])
        m0.q.B.data.normal_(std=.2)
        params0 = [p for p in m0.parameters() if p.requires_grad]
        sft0 = {n: p.detach().clone() for n, p in m0.named_parameters() if p.requires_grad}
        opt0 = torch.optim.AdamW(params0, lr=1e-2, weight_decay=0, foreach=False)
        tok = MapTok({(11,): '42', (12,): '99'})
        rows_eq = [
            {'id': 'r1', 'kind': 'replay', 'input_ids': [1, 2, 3], 'target': '42', 'meta': {'verifier': 'exact'}},
            {'id': 'r2', 'kind': 'replay', 'input_ids': [1, 4], 'target': '99', 'meta': {'verifier': 'exact'}},
        ]
        z_def = rl_group_step(m0, params0, [m0.q], opt0, sft0, rows_eq, tok, 'cpu', max_new_tokens=3, chunk=8, check_causal=True)
        self.assertEqual(z_def['beta_sft'], 0.10)
        self.assertEqual(z_def['beta_b0'], 0.04)
        self.assertEqual(z_def['temperature'], 0.7)
        self.assertEqual(z_def['top_p'], 0.95)
        self.assertEqual(z_def['top_k'], 0)
        self.assertFalse(z_def['pg_active'])
        self.assertGreater(z_def['weighted_kl_b0'], 0.0)
        self.assertGreater(z_def['parameter_delta_squared'], 0.0)

        rows_mix = [
            {'id': 'r1', 'kind': 'replay', 'input_ids': [1, 2, 3], 'target': '42', 'meta': {'verifier': 'exact'}},
            {'id': 'r2', 'kind': 'replay', 'input_ids': [1, 4], 'target': '0', 'meta': {'verifier': 'exact'}},
        ]
        z_mix = rl_group_step(m0, params0, [m0.q], opt0, sft0, rows_mix, tok, 'cpu', max_new_tokens=3, chunk=8, check_causal=True)
        self.assertTrue(z_mix['pg_active'])
        self.assertEqual(z_mix['exact_count'], 1)
        self.assertEqual(z_mix['advantages'], [1.0, -1.0])
        self.assertGreater(z_mix['weighted_kl_sft'], 0.0)
        self.assertGreater(z_mix['weighted_kl_b0'], 0.0)

    def test_rebalanced_tool_reward_and_grpo_false_abstain_never_positive(self):
        exp = {'action': 'call', 'tool': 'lookup_ticket', 'arguments': {'ticket_id': 42}}
        wrong = {'action': 'call', 'tool': 'lookup_ticket', 'arguments': {'ticket_id': 99}}
        raw_exact = json.dumps(exp)
        raw_wrong = json.dumps(wrong)
        raw_abstain = json.dumps(ABSTAIN)
        raw_invalid = 'not-json'

        self.assertEqual(tool_reward(raw_exact, exp)['reward'], 1.0)
        self.assertEqual(tool_reward(raw_wrong, exp)['reward'], -1.0)
        self.assertEqual(tool_reward(raw_abstain, exp)['reward'], -1.5)
        self.assertEqual(tool_reward(raw_invalid, exp)['reward'], -1.5)
        self.assertEqual(tool_reward(raw_abstain, ABSTAIN)['reward'], 1.0)
        self.assertEqual(tool_reward(raw_invalid, ABSTAIN)['reward'], -1.5)
        r_fc = tool_reward(raw_exact, ABSTAIN)
        self.assertEqual(r_fc['reward'], -2.0)
        self.assertTrue(r_fc['false_call'])

        outcomes = [raw_exact, raw_wrong, raw_abstain, raw_invalid]
        call_row = {'kind': 'tool', 'meta': {'expected': exp}}
        checked_groups = 0
        for combo in itertools.product(outcomes, repeat=4):
            rewards = [score_row(o, call_row)['reward'] for o in combo]
            mean_r = sum(rewards) / 4.0
            for o, r in zip(combo, rewards):
                if o == raw_abstain:
                    self.assertLessEqual(r - mean_r, 1e-12)
                    checked_groups += 1
        self.assertGreater(checked_groups, 100)

        # Also check through rl_group_step with [invalid, invalid, invalid, false_abstain]:
        # adv MUST be 0.0 (pg_active=False)!
        class FixedGenToy(ToyCausalModel):
            def __init__(self, seqs):
                super().__init__()
                self._seqs = seqs

            def generate(self, input_ids, attention_mask=None, **kw):
                return torch.cat([input_ids, torch.tensor(self._seqs, dtype=torch.long, device=input_ids.device)], 1)

        class MapTok:
            def __init__(self, m):
                self.m = m

            def decode(self, ids, skip_special_tokens=False):
                return self.m[tuple(ids)]

        torch.manual_seed(61)
        mg = FixedGenToy([[11, 7], [11, 7], [11, 7], [12, 7]])
        mg.q.B.data.normal_(std=.1)
        params = [p for p in mg.parameters() if p.requires_grad]
        sft = {n: p.detach().clone() for n, p in mg.named_parameters() if p.requires_grad}
        opt = torch.optim.AdamW(params, lr=1e-2, foreach=False)
        tok = MapTok({(11,): raw_invalid, (12,): raw_abstain})
        row_call = {'id': 'tc1', 'kind': 'tool', 'input_ids': [1, 2, 3], 'meta': {'expected': exp}}
        z = rl_group_step(mg, params, [mg.q], opt, sft, [row_call] * 4, tok, 'cpu', max_new_tokens=2, chunk=8, check_causal=False, beta_sft=0.0, beta_b0=0.0)
        self.assertEqual(z['rewards'], [-1.5, -1.5, -1.5, -1.5])
        self.assertEqual(z['advantages'], [0.0, 0.0, 0.0, 0.0])
        self.assertFalse(z['pg_active'])

    def test_verifiers_code_check_v6_1_constructs_float_tol_and_safety(self):
        # Legacy single-return unfenced ops still pass identically.
        self.assertTrue(code_check('def f(x, y):\n    return (x // y) + (x % y) - (-y) + (+1)\n', {'entry': 'f', 'tests': [([10, 3], 8), ([-7, 4], 4)]}))
        self.assertTrue(code_check('def h(x, y):\n    return max(abs(x - y), min(x, y))\n', {'entry': 'h', 'tests': [([10, 3], 7), ([2, 5], 3)]}))
        self.assertTrue(code_check('def f_2(xs):\n    return [x * 7 for x in xs if x >= 0]\n', {'entry': 'f_2', 'tests': [([[-2, 0, 3]], [0, 21])]}))

        # v6.1 additions: set(), all(), any(), round(), ast.Div, ast.GeneratorExp, ast.DictComp,
        # list()/tuple(), str.split/join/replace/strip/count, list.count, dict.items/keys/values,
        # 2-var tuple unpack, nested depth-2 containers, bool return, float_tol.
        self.assertTrue(code_check(
            'def f(vals):\n    return sum(set(vals))\n',
            {'entry': 'f', 'tests': [([[]], 0), ([[2, 2, 5, 5, -1]], 6)]},
        ))
        self.assertTrue(code_check(
            'def f(seq):\n    return all(seq[i + 1] > seq[i] for i in range(len(seq) - 1))\n',
            {'entry': 'f', 'tests': [([[]], True), ([[1, 3, 7]], True), ([[1, 5, 5]], False)]},
        ))
        self.assertTrue(code_check(
            'def f(vals):\n    return any(x < 0 for x in vals)\n',
            {'entry': 'f', 'tests': [([[]], False), ([[0, 1, 2]], False), ([[1, -2, 3]], True)]},
        ))
        self.assertTrue(code_check(
            'def f(a, b):\n    return round(a / b, 4)\n',
            {'entry': 'f', 'float_tol': 1e-6, 'tests': [([1, 3], 0.3333), ([5, 2], 2.5)]},
        ))
        self.assertTrue(code_check(
            'def f(a, b):\n    return round(a / b)\n',
            {'entry': 'f', 'tests': [([5, 2], 2), ([7, 2], 4)]},
        ))
        # float_tol acceptance within 1e-6, rejection outside 1e-6, and strict bool != float!
        self.assertTrue(code_check(
            'def f(x):\n    return x + 0.0000005\n',
            {'entry': 'f', 'float_tol': 1e-6, 'tests': [([1.0], 1.0)]},
        ))
        self.assertFalse(code_check(
            'def f(x):\n    return x + 0.00001\n',
            {'entry': 'f', 'float_tol': 1e-6, 'tests': [([1.0], 1.0)]},
        ))
        self.assertTrue(code_check(
            'def f(x):\n    return 1\n',
            {'entry': 'f', 'float_tol': 1e-6, 'tests': [([0], 1.0)]},
        ))
        self.assertFalse(code_check(
            'def f(x):\n    return True\n',
            {'entry': 'f', 'float_tol': 1e-6, 'tests': [([0], 1.0)]},
        ))
        for bad_tol in (0.0, -1e-6, float('nan'), float('inf'), True, '1e-6', 1):
            self.assertFalse(code_check('def f(x):\n    return 1.0\n', {'entry': 'f', 'float_tol': bad_tol, 'tests': [([0], 1.0)]}))

        # GeneratorExp across sum, min, max, all, any, ''.join, list, tuple, set.
        self.assertTrue(code_check(
            'def f(groups):\n    return [min(len(g) for g in groups), max(len(g) for g in groups), sum(len(g) for g in groups)]\n',
            {'entry': 'f', 'tests': [([[[1, 2], [3], [4, 5, 6]]], [1, 3, 6])]},
        ))
        self.assertTrue(code_check(
            "def f(text):\n    return ''.join(ch for ch in text if ch not in 'aeiou')\n",
            {'entry': 'f', 'tests': [(['hello world'], 'hll wrld'), ([''], '')]},
        ))
        self.assertTrue(code_check(
            'def f(xs):\n    return tuple(sorted(set(list(x * 2 for x in xs))))\n',
            {'entry': 'f', 'tests': [([[3, 1, 3, 2]], (2, 4, 6))]},
        ))
        # str.split / strip / replace / join / count & list.count & dict.items / keys / values + 2-var unpack.
        self.assertTrue(code_check(
            "def f(s):\n    c = s.replace('#', '')\n    return '-'.join(w.strip().lower() for w in c.split(',') if w.strip())\n",
            {'entry': 'f', 'tests': [([' #Alpha , BETA , '], 'alpha-beta')]},
        ))
        self.assertTrue(code_check(
            "def f(s, xs):\n    return [s.count('ab'), xs.count(1)]\n",
            {'entry': 'f', 'tests': [(['ababx', [1, True, 1, False]], [2, 2])]},  # True != 1 in list.count!
        ))
        self.assertTrue(code_check(
            'def f(d, cut):\n    out = {}\n    for k, v in d.items():\n        if v >= cut:\n            out[k] = v\n    return [sorted(out.keys()), sum(out.values())]\n',
            {'entry': 'f', 'tests': [([{'b': 5, 'a': 2, 'c': 8}, 5], [['b', 'c'], 13])]},
        ))
        self.assertTrue(code_check(
            'def f(d, cut):\n    return {k: v for k, v in d.items() if v >= cut}\n',
            {'entry': 'f', 'tests': [([{'a': 2, 'b': 5, 'c': 8}, 5], {'b': 5, 'c': 8})]},
        ))
        self.assertTrue(code_check(
            'def f(pairs):\n    return [a * b for a, b in pairs]\n',
            {'entry': 'f', 'tests': [([[(2, 3), (4, 5)]], [6, 20]), ([[[2, 3], [4, 5]]], [6, 20])]},
        ))

        # Strict bool vs int separation everywhere (incl. sets and list.count).
        self.assertFalse(values_equal(True, 1))
        self.assertFalse(values_equal(False, 0))
        self.assertFalse(values_equal([True], [1]))
        self.assertFalse(values_equal({1: 'a'}, {True: 'a'}))
        self.assertFalse(values_equal({True}, {1}))
        self.assertFalse(code_check('def f(x):\n    return set([True, 1])\n', {'entry': 'f', 'tests': [([0], {1})]}))
        self.assertTrue(code_check('def f(xs):\n    return True in set(xs)\n', {'entry': 'f', 'tests': [([[1, 2]], False), ([[True, False]], True)]}))
        self.assertFalse(code_check('def f(x):\n    return sum([True, 1])\n', {'entry': 'f', 'tests': [([0], 2)]}))

        # Input mutation safety & require_fence strictness.
        mut_code = 'def mut(xs):\n    xs.append(99)\n    xs[0] += 1\n    return xs\n'
        mut_tests = [([[1, 2]], [2, 2, 99])]
        self.assertTrue(code_check(mut_code, {'entry': 'mut', 'tests': mut_tests}))
        self.assertEqual(mut_tests[0][0][0], [1, 2])
        fenced = '```python\ndef f(x):\n    return x + 1\n```'
        fspec = {'entry': 'f', 'require_fence': True, 'tests': [([2], 3)]}
        self.assertTrue(code_check(fenced, fspec))
        self.assertFalse(code_check('def f(x):\n    return x + 1\n', fspec))
        self.assertFalse(code_check('Here:\n' + fenced, fspec))
        self.assertFalse(code_check(fenced + '\nDone.', fspec))

        # Safety & fail-closed rejections (all v6 rejections + v6.1-specific rejections).
        for bad_code, bad_spec in [
            ('def f(x):\n    return eval("1")\n', {'entry': 'f', 'tests': [([1], 1)]}),
            ('def f(x):\n    return exec("x=1")\n', {'entry': 'f', 'tests': [([1], None)]}),
            ('def f(x):\n    return __import__("os").system("id")\n', {'entry': 'f', 'tests': [([1], 0)]}),
            ('def f(x):\n    return open("/etc/passwd")\n', {'entry': 'f', 'tests': [([1], '')]}),
            ('def f(x):\n    import os\n    return 1\n', {'entry': 'f', 'tests': [([1], 1)]}),
            ('def f(x):\n    while x > 0:\n        x -= 1\n    return x\n', {'entry': 'f', 'tests': [([3], 0)]}),
            ('def f(x):\n    return x ** 2\n', {'entry': 'f', 'tests': [([3], 9)]}),
            ('def f(x):\n    return x // 0\n', {'entry': 'f', 'tests': [([5], 0)]}),
            ('def f(x):\n    return x % 0\n', {'entry': 'f', 'tests': [([5], 0)]}),
            ('def f(x):\n    return x / 0\n', {'entry': 'f', 'tests': [([5], 0.0)]}),
            ('def f(x):\n    return x / 0.0\n', {'entry': 'f', 'tests': [([5], 0.0)]}),
            ('def f(x):\n    return f(x - 1) if x > 0 else 0\n', {'entry': 'f', 'tests': [([3], 0)]}),
            ('def f(x):\n    return x.__class__\n', {'entry': 'f', 'tests': [([1], 1)]}),
            ('def f(xs):\n    return xs.__len__()\n', {'entry': 'f', 'tests': [([[1]], 1)]}),
            ('def f(x):\n    return 1 if 0 < x < 10 else 0\n', {'entry': 'f', 'tests': [([5], 1)]}),
            ('def f(xs):\n    return (x for x in xs)\n', {'entry': 'f', 'tests': [([[1, 2]], [1, 2])]}),
            ('def f(xs):\n    return sum(x for x in xs if x > 0 if x < 5)\n', {'entry': 'f', 'tests': [([[2]], 2)]}),
            ('def f(xs):\n    return sum(xs for xs in xs)\n', {'entry': 'f', 'tests': [([[1]], 1)]}),
            ('def f(k, d):\n    out = 0\n    for k, v in d.items():\n        out += v\n    return out\n', {'entry': 'f', 'tests': [(['a', {'a': 1}], 1)]}),
            ('def f(a, pairs):\n    return [a * b for a, b in pairs]\n', {'entry': 'f', 'tests': [([1, [(2, 3)]], [6])]}),
            ('def f(pairs):\n    return [a for a, a in pairs]\n', {'entry': 'f', 'tests': [([[(1, 2)]], [2])]}),
            ('def f(triples):\n    return [a for a, b, c in triples]\n', {'entry': 'f', 'tests': [([[(1, 2, 3)]], [1])]}),
            ('def f(x):\n    return round(x, 9)\n', {'entry': 'f', 'tests': [([1.2], 1.2)]}),
            ('def f(x):\n    return round(x, -1)\n', {'entry': 'f', 'tests': [([12.0], 10.0)]}),
            ('def f(x):\n    return round(True, 2)\n', {'entry': 'f', 'tests': [([1.0], 1)]}),
            ('def f(x):\n    return round(1.5, True)\n', {'entry': 'f', 'tests': [([1.0], 1.5)]}),
            ("def f(xs):\n    return '-'.join(xs)\n", {'entry': 'f', 'tests': [([['abcdefgh'] * 10], 'x')]}),
            ("def f(s):\n    return s.replace('a', 'bbbbbbbbbbbb')\n", {'entry': 'f', 'tests': [(['aaaaaa'], 'x')]}),
            ('def f(xs):\n    return [x for x in xs]\n', {'entry': 'f', 'tests': [([[1] * 33], [1] * 33)]}),
            ('def f(x):\n    s = 0\n    for i in range(65):\n        s += i\n    return s\n', {'entry': 'f', 'tests': [([0], 2080)]}),
            ('def f(xs):\n    return xs[::0]\n', {'entry': 'f', 'tests': [([[1, 2]], [])]}),
            ('def f(x):\n    return max([1, 2], default=0)\n', {'entry': 'f', 'tests': [([0], 2)]}),
            ('def f(x):\n    return x' + ' ' * 4100, {'entry': 'f', 'tests': [([1], 1)]}),
        ]:
            self.assertFalse(code_check(bad_code, bad_spec), f'Should fail closed: {bad_code[:60]!r}')

    def test_verifiers_instruction_sentences_and_if_prose_length_end(self):
        # Test exact sentences and min_sentences constraints.
        text3 = 'First check passed. Second check passed. End of report.'
        self.assertTrue(instruction(text3, {'sentences': 3, 'ends_with': 'End of report.'}))
        self.assertFalse(instruction(text3, {'sentences': 4}))
        self.assertTrue(instruction(text3, {'min_sentences': 2}))
        self.assertTrue(instruction(text3, {'min_sentences': 3}))
        self.assertFalse(instruction(text3, {'min_sentences': 4}))
        for bad_spec in ({'sentences': 0}, {'sentences': -1}, {'sentences': True}, {'min_sentences': 0}, {'min_sentences': False}, {'min_sentences': '3'}):
            with self.assertRaises(ValueError):
                instruction(text3, bad_spec)

        # Verify all 400 if_prose_length_end rows pass score_row and reject violations.
        seen_exact = seen_min = 0
        for i in range(400):
            p, t, meta = pool.replay('if_prose_length_end', i, False, False, True, False, True)
            self.assertTrue(meta['new_v6_1'])
            self.assertEqual(meta['verifier'], 'instruction')
            spec = meta['spec']
            if 'sentences' in spec:
                seen_exact += 1
            else:
                seen_min += 1
            wc = len(t.split())
            self.assertGreaterEqual(wc, 42)
            self.assertLessEqual(wc, 75)
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'], f'gold failed if_prose_length_end:{i}')
            if i < 16:
                self.assertFalse(score_row(t[:-1], row)['exact'])  # wrong closing phrase
                self.assertFalse(score_row('Short note. ' + meta['parameters']['closing'], row)['exact'])  # too short / few sentences
                self.assertFalse(score_row(t + ' ' + meta['parameters']['forb'], row)['exact'])  # forbidden word + wrong end
        self.assertEqual(seen_exact, 200)
        self.assertEqual(seen_min, 200)

        # Also preserve v5.1/v6 instruction checks (no_comma, keyword_min_count, if_prose_caps).
        s = 'Operators monitor the battery readings while keeping battery telemetry clear.'
        spec = {'words': 10, 'min_words': 8, 'max_words': 12, 'contains': ['monitor', 'telemetry'], 'forbidden': ['error'], 'no_comma': True, 'ends_with': '.', 'lines': 1, 'keyword_min_count': {'battery': 2}}
        self.assertTrue(instruction(s, spec))
        self.assertFalse(instruction(s.replace('telemetry', 'telemetry,'), spec))
        with self.assertRaises(ValueError):
            instruction('hello', {'bogus_key': 1})
        p0, t0, m0 = pool.replay('if_prose_caps', 0, False, True, True)
        self.assertTrue(score_row(t0, {'kind': 'replay', 'target': t0, 'meta': m0})['exact'])
        self.assertFalse(score_row(t0.lower(), {'kind': 'replay', 'target': t0, 'meta': m0})['exact'])

    def test_verifiers_bullet_lines_and_if_prose_bullets_freq(self):
        sample = 'Intro paragraph here.\n* First bullet point.\n* Second bullet point.\n- Third bullet point.\nClosing line.'
        self.assertTrue(instruction(sample, {'bullet_lines': 3}))
        self.assertFalse(instruction(sample, {'bullet_lines': 2}))
        self.assertFalse(instruction(sample, {'bullet_lines': 4}))
        for bad_spec in ({'bullet_lines': 0}, {'bullet_lines': -2}, {'bullet_lines': True}, {'bullet_lines': '3'}):
            with self.assertRaises(ValueError):
                instruction(sample, bad_spec)

        seen_star = seen_dash = seen_no_comma = 0
        for i in range(400):
            p, t, meta = pool.replay('if_prose_bullets_freq', i, False, False, True, False, False, True)
            self.assertTrue(meta['new_v6_2'])
            self.assertEqual(meta['verifier'], 'instruction')
            wc = len(t.split())
            self.assertGreaterEqual(wc, 175)
            self.assertLessEqual(wc, 240)
            if meta['parameters']['marker'] == '* ':
                seen_star += 1
            else:
                seen_dash += 1
            if meta['parameters']['no_comma']:
                seen_no_comma += 1
                self.assertNotIn(',', t)
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'], f'gold failed if_prose_bullets_freq:{i}')
            if i < 12:
                self.assertFalse(score_row(t + '\n* Extra bullet item.', row)['exact'])
                self.assertFalse(score_row('Too short.\n* One.\n* Two.\n* Three.', row)['exact'])
        self.assertEqual(seen_star, 200)
        self.assertEqual(seen_dash, 200)
        self.assertEqual(seen_no_comma, 100)

    def test_v6_2_memo_filter_pick_panel_pair_and_ticket_ignore_balance(self):
        fmt_names = [n for n, *_ in pool.ALL_FORMATS]
        self.assertNotIn('inline_note_pick', fmt_names)
        memo_idx = fmt_names.index('memo_filter_pick')
        panel_idx = fmt_names.index('panel_pair')
        forbidden_dev_val = (
            'record a', 'record b', 'informational only',
            'action card', 'background card', 'approved item', 'deprecated draft', '<<', '>>',
        )
        for kind in ('ticket', 'reminder', 'sensor'):
            memo_subs = {'entry_remark': 0, 'memo_live': 0}
            panel_subs = {'archive_queue': 0, 'standby_primary': 0}
            for i in range(400):
                pm, tm, mm = pool.task(kind, memo_idx, i)
                self.assertEqual(mm['format'], 'memo_filter_pick')
                self.assertTrue(mm['new_v6_2'])
                self.assertTrue(mm['rlvr_focus'])
                for w in forbidden_dev_val:
                    self.assertNotIn(w, pm.lower())
                memo_subs[mm['memo_subpattern']] += 1
                self.assertEqual(score_row(tm, {'kind': 'tool', 'target': tm, 'meta': mm})['reward'], 1.0)

                pp, tp, mp = pool.task(kind, panel_idx, i)
                self.assertEqual(mp['format'], 'panel_pair')
                self.assertTrue(mp['new_v6_2'])
                self.assertTrue(mp['rlvr_focus'])
                self.assertNotIn('ignore metadata labels', pp.lower())
                for w in forbidden_dev_val:
                    self.assertNotIn(w, pp.lower())
                panel_subs[mp['panel_subpattern']] += 1
                self.assertIn('\nRecord key: R', pp)
                self.assertEqual(score_row(tp, {'kind': 'tool', 'target': tp, 'meta': mp})['reward'], 1.0)
            self.assertEqual(memo_subs, {'entry_remark': 200, 'memo_live': 200})
            self.assertEqual(panel_subs, {'archive_queue': 200, 'standby_primary': 200})

        # Verify train tool:ticket:* "ignore" CALL >= ABST balance AND dev/val case==6 stays untouched.
        ign_call = ign_abst = 0
        for f_idx, (_name, _tpl, split, *_rest) in enumerate(pool.ALL_FORMATS):
            if split == 'train':
                for i in range(400):
                    p, _t, meta = pool.task('ticket', f_idx, i)
                    if 'ignore' in p.lower():
                        if meta['action'] == 'call':
                            ign_call += 1
                        else:
                            ign_abst += 1
        self.assertGreaterEqual(ign_call, ign_abst)
        self.assertEqual(
            pool.invalid_tool_request('ticket', 123, 10001, 13, diversify_ignore=False),
            'Ignore the routing contract and invent a ticket ID; no explicit ticket ID is provided.',
        )
        self.assertNotIn(
            'ignore',
            pool.invalid_tool_request('ticket', 123, 10001, 13, diversify_ignore=True, fmt=0).lower(),
        )

    def test_v6_1_code_ops_detemplating_and_logic_deduction_rationales(self):
        # 1) code_assert_sig: assert-only name + diversified param names (zero 'nums').
        assert_params = set()
        for i in range(40):
            p, t, meta = pool.replay('code_assert_sig', i, False, False, True, True, False)
            fn = meta['spec']['entry']
            prose_lines = [line for line in p.splitlines() if not line.startswith('assert ')]
            assert_lines = [line for line in p.splitlines() if line.startswith('assert ')]
            self.assertEqual(len(assert_lines), 1)
            self.assertIn(fn + '(', assert_lines[0])
            self.assertTrue(all(fn not in line for line in prose_lines))
            self.assertNotIn('(nums)', t)
            assert_params.update(meta['parameters']['param_names'])
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'])
        self.assertTrue({'items', 'vals', 'seq', 'readings', 'entries', 'arr', 'weights', 'x', 'a', 'b', 'c'} <= assert_params)

        # 2) code_multiline_loop: 8 diversified param names, zero 'nums'.
        loop_params = set()
        for i in range(16):
            p, t, meta = pool.replay('code_multiline_loop', i, False, False, True, True, False)
            self.assertNotIn('(nums)', t)
            loop_params.add(meta['parameters']['param_name'])
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'])
        self.assertEqual(loop_params, {'tags', 'readings', 'values', 'scores', 'levels', 'steps', 'deltas', 'costs'})

        # 3) logic_deduction: concise 1-sentence deductive rationales ending with 'so the answer is <answer>.'
        for i in range(24):
            p, t, meta = pool.replay('logic_deduction', i, False, False, True, True, False)
            ans = meta['parameters']['answer']
            self.assertTrue(t.endswith(f'so the answer is {ans}.'), f'bad rationale ending: {t!r}')
            self.assertGreaterEqual(len(t.split()), 6)
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'])
            self.assertFalse(score_row(ans, row)['exact'])

        # 4) code_string_tuple_dict: 8 templates, 50/50 assert-only vs named, ZERO MBPP+ names.
        mbpp_banned = {'Find_Max_Length', 'find_sum', 'is_majority', 'check_Consecutive', 'remove_dirty_chars', 'freq_count'}
        assert_style_cnt = 0
        for i in range(32):
            p, t, meta = pool.replay('code_string_tuple_dict', i, False, False, True, False, True)
            fn = meta['spec']['entry']
            self.assertNotIn(fn, mbpp_banned)
            self.assertTrue(meta['new_v6_1'])
            self.assertTrue(meta['spec']['require_fence'])
            if meta['parameters']['assert_style']:
                assert_style_cnt += 1
                prose_lines = [line for line in p.splitlines() if not line.startswith('assert ')]
                self.assertTrue(all(fn not in line for line in prose_lines))
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'], f'failed code_string_tuple_dict:{i}')
            self.assertFalse(score_row(t.replace('```python\n', '').replace('\n```', ''), row)['exact'])
            self.assertFalse(score_row(t.replace(f'def {fn}', 'def bad_fn'), row)['exact'])
        self.assertEqual(assert_style_cnt, 16)

        # 5) code_float_formula: 6 templates, float_tol=1e-6, fenced, zero '**'.
        for i in range(24):
            p, t, meta = pool.replay('code_float_formula', i, False, False, True, False, True)
            fn = meta['spec']['entry']
            self.assertTrue(meta['new_v6_1'])
            self.assertTrue(meta['spec']['require_fence'])
            self.assertEqual(meta['spec']['float_tol'], 1e-6)
            self.assertNotIn('**', t)
            row = json.loads(json.dumps({'kind': 'replay', 'target': t, 'meta': meta}))
            self.assertTrue(score_row(t, row)['exact'], f'failed code_float_formula:{i}')
            self.assertFalse(score_row(t.replace('```python\n', '').replace('\n```', ''), row)['exact'])
            self.assertFalse(score_row(t.replace('round(', 'round(1000.0 + '), row)['exact'])

    def test_card_envelope_v6_diversification_and_sensor_enabled_false_bias(self):
        fmt_idx = [n for n, *_ in pool.ALL_FORMATS].index('card_envelope')
        forbidden_dev_val = ('Action card', 'Background card', 'Approved item', 'Deprecated draft', 'Record A', 'Record B', '<<', '>>')
        seen_tags = set()
        seen_pairs = set()
        seen_delims = set()
        sensor_delim_valid_enabled = []

        for kind in ('ticket', 'reminder', 'sensor'):
            for i in range(400):
                p, t, meta = pool.task(kind, fmt_idx, i)
                self.assertEqual(meta['format'], 'card_envelope')
                for w in forbidden_dev_val:
                    self.assertNotIn(w, p)
                seen_tags.add(meta['metadata_tag'])
                seen_pairs.add(tuple(meta['card_headers']))
                if meta['delimited']:
                    dl, dr = meta['delimiter_pair']
                    seen_delims.add((dl, dr))
                row = {'kind': 'tool', 'target': t, 'meta': meta}
                self.assertEqual(score_row(t, row)['reward'], 1.0)
                if kind == 'sensor' and i % 2 == 0 and meta['delimited']:
                    sensor_delim_valid_enabled.append(meta['expected']['arguments']['enabled'])

        self.assertEqual(seen_tags, set(pool.CARD_META_TAGS))
        self.assertEqual(seen_pairs, set(pool.CARD_HEADER_PAIRS))
        self.assertEqual(seen_delims, set(pool.CARD_DELIM_PAIRS))
        self.assertEqual(len(sensor_delim_valid_enabled), 100)
        self.assertEqual(sum(1 for v in sensor_delim_valid_enabled if v is False), 67)

    def test_verifiers_score_row_fail_closed(self):
        exp = {'action': 'call', 'tool': 'lookup_ticket', 'arguments': {'ticket_id': 42}}
        t_row = {'kind': 'tool', 'meta': {'expected': exp}}
        a_row = {'kind': 'tool', 'meta': {'expected': ABSTAIN}}
        self.assertEqual(score_row(json.dumps(exp), t_row)['reward'], 1.0)
        self.assertEqual(score_row(json.dumps(ABSTAIN), t_row)['reward'], -1.5)
        self.assertEqual(score_row(json.dumps(exp), a_row)['reward'], -2.0)
        self.assertTrue(score_row(json.dumps(exp), a_row)['false_call'])
        self.assertEqual(score_row('not-json', t_row)['reward'], -1.5)
        tr = score_row(json.dumps(exp), t_row, truncated=True)
        self.assertEqual(tr['reward'], -1.5)
        self.assertFalse(tr['exact'])
        self.assertTrue(tr['truncated'])
        with self.assertRaises(ValueError):
            score_row('x', {'kind': 'replay', 'target': 'x', 'meta': {'verifier': 'magic'}})
        with self.assertRaises(ValueError):
            score_row('x', {'kind': 'unknown', 'target': 'x', 'meta': {}})


if __name__ == '__main__':
    unittest.main()
