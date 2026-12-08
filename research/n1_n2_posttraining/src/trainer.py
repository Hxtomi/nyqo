"""Token-weighted padded-microbatch accumulation, rank=8/alpha=4 (scale=0.5)
mixed-precision LoRA, exact streamed full-vocab single/dual KL (DEFAULT_BETA_KL_B0=0.12,
DEFAULT_SFT_LR=6e-5, DEFAULT_SFT_WEIGHT_DECAY=0.80), rebalanced centered-advantage GRPO
(beta_sft=0.10, beta_b0=0.04, T=0.7, top_p=0.95), and left-padded batched generation (v6.3).
No top-k approximation; frozen head/references. CPU and CUDA share identical code.
"""
import contextlib, ctypes, gc, json, math
from pathlib import Path
import torch
import torch.nn.functional as F

RANK = 8
ALPHA = 4
DEFAULT_BETA_KL_B0 = 0.12
DEFAULT_SFT_LR = 6e-5
DEFAULT_SFT_WEIGHT_DECAY = 0.80


class FrozenFP32Head(torch.nn.Module):
    def __init__(self, base, chunk=8192):
        super().__init__()
        self.weight = base.weight
        self.weight.requires_grad_(False)
        self.chunk = chunk

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return torch.cat([F.linear(x.float(), self.weight[a:a + self.chunk].float()) for a in range(0, len(self.weight), self.chunk)], -1)


class MixedLoRA(torch.nn.Module):
    def __init__(self, base, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.enabled = True
        self.A = torch.nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device, dtype=torch.float32) * .01)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        with torch.autocast(x.device.type, enabled=False):
            d = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return (y.float() + d).to(y.dtype)


def targets(model):
    return [
        (n, m) for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and any(k in n for k in ('.self_attn.', '.feed_forward.', '.conv.in_proj', '.conv.out_proj'))
    ]


def attach(model, rank=RANK, alpha=ALPHA):
    for p in model.parameters():
        p.requires_grad_(False)
    mods = []
    for name, m in targets(model):
        a, b = name.rsplit('.', 1)
        parent = model.get_submodule(a)
        q = MixedLoRA(m, rank=rank, alpha=alpha)
        setattr(parent, b, q)
        mods.append(q)
    if not isinstance(model.get_output_embeddings(), FrozenFP32Head):
        model.set_output_embeddings(FrozenFP32Head(model.get_output_embeddings()))
    return [p for p in model.parameters() if p.requires_grad], mods


@contextlib.contextmanager
def disabled(mods):
    old = [q.enabled for q in mods]
    try:
        for q in mods:
            q.enabled = False
        yield
    finally:
        for q, v in zip(mods, old):
            q.enabled = v


class Streamed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ref, w, labels, cw, kw, chunk):
        with torch.autocast(h.device.type, enabled=False):
            return Streamed._forward(ctx, h, ref, w, labels, cw, kw, chunk)

    @staticmethod
    def _forward(ctx, h, ref, w, labels, cw, kw, chunk):
        assert not ref.requires_grad and not w.requires_grad
        assert h.ndim == 2 and ref.shape == h.shape and len(labels) == len(h)
        assert torch.isfinite(h).all() and torch.isfinite(ref).all()
        # Two complete vocabulary passes: exact partition then KL numerator.
        hf = h.float()
        rf = ref.float()
        n = len(h)
        v = len(w)
        lz = torch.full((n,), -torch.inf, device=h.device)
        rz = lz.clone()
        for a in range(0, v, chunk):
            weight = w[a:a + chunk].float()
            z = hf @ weight.T
            q = rf @ weight.T
            lz = torch.logaddexp(lz, torch.logsumexp(z, -1))
            rz = torch.logaddexp(rz, torch.logsumexp(q, -1))
        correct = (hf * w[labels].float()).sum(-1)
        ce = (cw * (lz - correct)).sum()
        kl = torch.zeros((), device=h.device)
        for a in range(0, v, chunk):
            weight = w[a:a + chunk].float()
            lp = hf @ weight.T - lz[:, None]
            lr = rf @ weight.T - rz[:, None]
            kl += (kw * (lr.exp() * (lr - lp)).sum(-1)).sum()
        ctx.save_for_backward(h, ref, w, labels, cw, kw, lz, rz)
        ctx.chunk = chunk
        ctx.mark_non_differentiable(ce, kl)
        return ce + kl, ce, kl

    @staticmethod
    def backward(ctx, up, *_):
        with torch.autocast(ctx.saved_tensors[0].device.type, enabled=False):
            return Streamed._backward(ctx, up)

    @staticmethod
    def _backward(ctx, up):
        h, ref, w, labels, cw, kw, lz, rz = ctx.saved_tensors
        dh = torch.zeros_like(h, dtype=torch.float32)
        hf = h.float()
        rf = ref.float()
        for a in range(0, len(w), ctx.chunk):
            weight = w[a:a + ctx.chunk].float()
            p = (hf @ weight.T - lz[:, None]).exp()
            q = (rf @ weight.T - rz[:, None]).exp()
            dz = (cw + kw)[:, None] * p - kw[:, None] * q
            valid = (labels >= a) & (labels < a + len(weight))
            idx = torch.where(valid)[0]
            dz[idx, labels[idx] - a] -= cw[idx]
            dh += dz @ weight
        return (dh * up).to(h.dtype), None, None, None, None, None, None


class StreamedDual(torch.autograd.Function):
    """Exact full-vocab FP32 streamed loss + gradient for:
    ce + sum_i kw_sft_i * KL(q_sft_i || p_i) + sum_i kw_b0_i * KL(q_b0_i || p_i).
    Zero top-k approximation.
    """
    @staticmethod
    def forward(ctx, h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, chunk):
        with torch.autocast(h.device.type, enabled=False):
            return StreamedDual._forward(ctx, h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, chunk)

    @staticmethod
    def _forward(ctx, h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, chunk):
        assert not ref_sft.requires_grad and not ref_b0.requires_grad and not w.requires_grad
        assert h.ndim == 2 and ref_sft.shape == h.shape and ref_b0.shape == h.shape and len(labels) == len(h)
        assert torch.isfinite(h).all() and torch.isfinite(ref_sft).all() and torch.isfinite(ref_b0).all()
        hf = h.float()
        rs = ref_sft.float()
        rb = ref_b0.float()
        n = len(h)
        v = len(w)
        lz = torch.full((n,), -torch.inf, device=h.device)
        rz_s = lz.clone()
        rz_b = lz.clone()
        for a in range(0, v, chunk):
            weight = w[a:a + chunk].float()
            lz = torch.logaddexp(lz, torch.logsumexp(hf @ weight.T, -1))
            rz_s = torch.logaddexp(rz_s, torch.logsumexp(rs @ weight.T, -1))
            rz_b = torch.logaddexp(rz_b, torch.logsumexp(rb @ weight.T, -1))
        correct = (hf * w[labels].float()).sum(-1)
        ce = (cw * (lz - correct)).sum()
        kl_sft = torch.zeros((), device=h.device)
        kl_b0 = torch.zeros((), device=h.device)
        for a in range(0, v, chunk):
            weight = w[a:a + chunk].float()
            lp = hf @ weight.T - lz[:, None]
            ls = rs @ weight.T - rz_s[:, None]
            lb = rb @ weight.T - rz_b[:, None]
            kl_sft += (kw_sft * (ls.exp() * (ls - lp)).sum(-1)).sum()
            kl_b0 += (kw_b0 * (lb.exp() * (lb - lp)).sum(-1)).sum()
        ctx.save_for_backward(h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, lz, rz_s, rz_b)
        ctx.chunk = chunk
        ctx.mark_non_differentiable(ce, kl_sft, kl_b0)
        return ce + kl_sft + kl_b0, ce, kl_sft, kl_b0

    @staticmethod
    def backward(ctx, up, *_):
        with torch.autocast(ctx.saved_tensors[0].device.type, enabled=False):
            return StreamedDual._backward(ctx, up)

    @staticmethod
    def _backward(ctx, up):
        h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, lz, rz_s, rz_b = ctx.saved_tensors
        dh = torch.zeros_like(h, dtype=torch.float32)
        hf = h.float()
        rs = ref_sft.float()
        rb = ref_b0.float()
        for a in range(0, len(w), ctx.chunk):
            weight = w[a:a + ctx.chunk].float()
            p = (hf @ weight.T - lz[:, None]).exp()
            qs = (rs @ weight.T - rz_s[:, None]).exp()
            qb = (rb @ weight.T - rz_b[:, None]).exp()
            dz = (cw + kw_sft + kw_b0)[:, None] * p - kw_sft[:, None] * qs - kw_b0[:, None] * qb
            valid = (labels >= a) & (labels < a + len(weight))
            idx = torch.where(valid)[0]
            dz[idx, labels[idx] - a] -= cw[idx]
            dh += dz @ weight
        return (dh * up).to(h.dtype), None, None, None, None, None, None, None, None


def numerator(h, ref, w, labels, beta=.1, chunk=8192, ce_weights=None, kl_weights=None):
    labels = torch.as_tensor(labels, device=h.device, dtype=torch.long)
    cw = torch.ones(len(h), device=h.device, dtype=torch.float32) if ce_weights is None else torch.as_tensor(ce_weights, device=h.device, dtype=torch.float32)
    kw = torch.full((len(h),), beta, device=h.device, dtype=torch.float32) if kl_weights is None else torch.as_tensor(kl_weights, device=h.device, dtype=torch.float32)
    return Streamed.apply(h, ref, w, labels, cw, kw, chunk)


def numerator_dual(h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, chunk=8192):
    labels = torch.as_tensor(labels, device=h.device, dtype=torch.long)
    cw = torch.as_tensor(cw, device=h.device, dtype=torch.float32)
    kw_sft = torch.as_tensor(kw_sft, device=h.device, dtype=torch.float32)
    kw_b0 = torch.as_tensor(kw_b0, device=h.device, dtype=torch.float32)
    if cw.ndim == 0:
        cw = cw.expand(len(h)).contiguous()
    if kw_sft.ndim == 0:
        kw_sft = kw_sft.expand(len(h)).contiguous()
    if kw_b0.ndim == 0:
        kw_b0 = kw_b0.expand(len(h)).contiguous()
    return StreamedDual.apply(h, ref_sft, ref_b0, w, labels, cw, kw_sft, kw_b0, chunk)


def hidden(model, row, device):
    prefix = row['input_ids']
    target = row['target_ids']
    x = torch.tensor([prefix + target], device=device)
    return model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state[0, len(prefix) - 1:len(prefix) + len(target) - 1]


def hidden_batch(model, rows, device, pad_id=0):
    """Right-padded causal batch forward extracting ONLY active target-prediction
    hidden states. Padding tokens never enter loss/KL; mathematically identical to
    single-row hidden() because causal conv1d & attention only look left.
    """
    seqs = [r['input_ids'] + r['target_ids'] for r in rows]
    ml = max(len(s) for s in seqs)
    x = torch.tensor([s + [pad_id] * (ml - len(s)) for s in seqs], device=device, dtype=torch.long)
    am = torch.tensor([[1] * len(s) + [0] * (ml - len(s)) for s in seqs], device=device, dtype=torch.long)
    out = model.model(input_ids=x, attention_mask=am, use_cache=False).last_hidden_state
    hs = []
    ys = []
    spans = []
    off = 0
    for i, r in enumerate(rows):
        p = len(r['input_ids'])
        t = len(r['target_ids'])
        hs.append(out[i, p - 1:p + t - 1])
        ys.extend(r['target_ids'])
        spans.append((off, t))
        off += t
    return torch.cat(hs, 0), ys, spans


def group_step(model, mods, optimizer, rows, device='cpu', chunk=8192, normalization_tokens=None, microbatch_size=16, beta_kl_b0=DEFAULT_BETA_KL_B0):
    """Exactly sum token numerators / fixed normalizer over padded microbatches.
    Microbatch size/length/order changes cannot alter token objective weights.
    Passes beta=beta_kl_b0 explicitly into numerator() and logs beta_kl_b0.
    """
    actual = sum(len(r['target_ids']) for r in rows)
    denom = actual if normalization_tokens is None else normalization_tokens
    assert actual > 0 and denom > 0
    optimizer.zero_grad(set_to_none=True)
    wd = float(optimizer.param_groups[0].get('weight_decay', 0.0)) if optimizer.param_groups else 0.0
    ledger = {
        'target_tokens': actual, 'normalization_tokens': denom,
        'per_token_objective_coefficient': 1 / denom,
        'task_tokens': 0, 'replay_tokens': 0,
        'ce_numerator': 0., 'retention_numerator': 0.,
        'beta_kl_b0': beta_kl_b0,
        'weight_decay': wd,
        'microbatch_size': microbatch_size, 'microbatches': 0,
    }
    for k in range(0, len(rows), microbatch_size):
        mb = rows[k:k + microbatch_size]
        ledger['microbatches'] += 1
        with torch.no_grad(), disabled(mods):
            ref, _, _ = hidden_batch(model, mb, device)
            ref = ref.detach()
        h, ys, _ = hidden_batch(model, mb, device)
        num, ce, kl = numerator(h, ref, model.get_output_embeddings().weight, ys, beta=beta_kl_b0, chunk=chunk)
        loss = num / denom
        assert torch.isfinite(loss)
        loss.backward()
        ledger['ce_numerator'] += float(ce)
        ledger['retention_numerator'] += float(kl)
        for r in mb:
            ledger['replay_tokens' if r['kind'] == 'replay' else 'task_tokens'] += len(r['target_ids'])
        del h, ref, num, ce, kl, loss
    p = [p for p in model.parameters() if p.requires_grad]
    g = float(torch.nn.utils.clip_grad_norm_(p, 1.))
    assert math.isfinite(g) and g > 0
    assert all(x.grad is None or torch.isfinite(x.grad).all() for x in p)
    optimizer.step()
    ledger.update(
        gradient_norm=g,
        replay_token_fraction=ledger['replay_tokens'] / actual,
        replay_objective_coefficient_sum=ledger['replay_tokens'] / denom,
        task_objective_coefficient_sum=ledger['task_tokens'] / denom,
        loss=(ledger['ce_numerator'] + ledger['retention_numerator']) / denom,
    )
    return ledger


def groups(rows, token_budget=256):
    out = []
    tokens = 0
    for r in rows:
        if out and tokens + len(r['target_ids']) > token_budget:
            yield out
            out = []
            tokens = 0
        out.append(r)
        tokens += len(r['target_ids'])
    if out:
        yield out


def train(model, mods, rows, schedule, output, device='cpu', token_budget=256, max_groups=None, lr=DEFAULT_SFT_LR, microbatch_size=16, chunk=8192, beta_kl_b0=DEFAULT_BETA_KL_B0, weight_decay=DEFAULT_SFT_WEIGHT_DECAY):
    by = {r['id']: r for r in rows}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)
    records = []
    for index, batch in enumerate(groups((by[i] for i in schedule), token_budget)):
        if max_groups is not None and index >= max_groups:
            break
        z = group_step(model, mods, opt, batch, device, chunk=chunk, normalization_tokens=token_budget, microbatch_size=microbatch_size, beta_kl_b0=beta_kl_b0)
        z.update(index=index, row_ids=[r['id'] for r in batch])
        records.append(z)
        Path(output).write_text(json.dumps(records, indent=2))
    return records


def generate_batch(model, rows, tokenizer, device, max_new_tokens=128, do_sample=True, seed=20261204, pad_id=0, eos_id=7, temperature=0.7, top_p=0.95, top_k=0):
    """Left-padded batched generation with exact attention mask and first-EOS
    trimming. Trailing post-EOS pad tokens are stripped before decoding/rewards.
    """
    prompts = [r['input_ids'] for r in rows]
    ml = max(len(p) for p in prompts)
    x = torch.tensor([[pad_id] * (ml - len(p)) + p for p in prompts], device=device, dtype=torch.long)
    am = torch.tensor([[0] * (ml - len(p)) + [1] * len(p) for p in prompts], device=device, dtype=torch.long)
    if do_sample:
        torch.manual_seed(seed)
    kw = dict(
        input_ids=x, attention_mask=am, do_sample=do_sample, num_beams=1,
        max_new_tokens=max_new_tokens, eos_token_id=eos_id, pad_token_id=pad_id, use_cache=True,
    )
    if do_sample:
        kw.update(temperature=temperature, top_p=top_p, top_k=top_k)
    else:
        kw.update(temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        gen = model.generate(**kw)[:, ml:]
    results = []
    for i in range(len(rows)):
        seq = gen[i].tolist()
        if eos_id in seq:
            end = seq.index(eos_id)
            out = seq[:end + 1]
            truncated = False
            raw = tokenizer.decode(seq[:end], skip_special_tokens=False)
        else:
            out = seq
            truncated = True
            raw = tokenizer.decode(seq, skip_special_tokens=False)
        results.append((out, raw, truncated))
    return results


def _trim_mem():
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


def export_checks(model, rows, device, check_bf16=True, extra_fp32_rows=None):
    """Live BF16 equivalence + batched-vs-unbatched parity (ratified v4 gates) and
    unchanged FP32 <=1e-3 prefix, <=1e-4 batched, <=1e-4 merge gates.
    Restores exact base bytes between dtype arms; leaves final FP32 merged model.
    When extra_fp32_rows is given, FP32 batch/trunc/merge gates run across
    list(rows) + list(extra_fp32_rows) with zero extra model copy.
    """
    wrappers = []
    for n, q in list(model.named_modules()):
        if isinstance(q, MixedLoRA):
            a, b = n.rsplit('.', 1)
            wrappers.append((model.get_submodule(a), b, q))

    def logits_fp32(x):
        head = model.get_output_embeddings()
        return head(x) if isinstance(head, FrozenFP32Head) else x.float() @ head.weight.float().T

    def probe(probe_rows):
        out = []
        with torch.no_grad():
            for r in probe_rows:
                h = hidden(model, r, device)
                pos = sorted(set([0, len(h) - 1]))
                v = logits_fp32(h[pos])
                y = torch.tensor([r['target_ids'][k] for k in pos], device=device)
                lp = v.log_softmax(-1)
                nll = -lp[torch.arange(len(pos), device=device), y]
                out.append((v, nll, lp))
        return out

    def probe_batch_diff(probe_rows):
        with torch.no_grad():
            hb, _, spans = hidden_batch(model, probe_rows, device)
            max_l = 0.
            max_kl = 0.
            for r, (off, t) in zip(probe_rows, spans):
                hs = hidden(model, r, device)
                pos = sorted(set([0, t - 1]))
                va = logits_fp32(hb[off:off + t][pos])
                vb = logits_fp32(hs[pos])
                lpa = va.log_softmax(-1)
                lpb = vb.log_softmax(-1)
                max_l = max(max_l, float((va - vb).abs().max()))
                max_kl = max(max_kl, float((lpa.exp() * (lpa - lpb)).sum(-1).abs().max()))
        return max_l, max_kl

    def merge():
        for p, l, q in wrappers:
            with torch.no_grad():
                q.base.weight.copy_((q.base.weight.float() + q.scale * (q.B @ q.A)).to(q.base.weight.dtype))
            setattr(p, l, q.base)

    result = {}
    if check_bf16:
        bl, bkl = probe_batch_diff(rows)
        result['bf16_batch_logit_max_abs'] = bl
        result['bf16_batch_kl_max'] = bkl
        assert bkl <= .015 and bl <= 1., result
        originals = [q.base.weight.detach().clone() for _, _, q in wrappers]
        before = probe(rows)
        merge()
        after = probe(rows)
        result['bf16_logit_max_abs'] = max(float((a[0] - b[0]).abs().max()) for a, b in zip(before, after))
        result['bf16_target_nll_max_abs'] = max(float((a[1] - b[1]).abs().max()) for a, b in zip(before, after))
        result['bf16_kl_max'] = max(float((a[2].exp() * (a[2] - b[2])).sum(-1).abs().max()) for a, b in zip(before, after))
        assert result['bf16_kl_max'] <= .005 and result['bf16_target_nll_max_abs'] <= .02 and result['bf16_logit_max_abs'] <= 1., result
        for (p, l, q), v in zip(wrappers, originals):
            with torch.no_grad():
                q.base.weight.copy_(v)
            setattr(p, l, q)
        del originals, before, after
        _trim_mem()
    fp32_rows = list(rows) + list(extra_fp32_rows or [])
    model.float()
    _trim_mem()
    fbl, _ = probe_batch_diff(fp32_rows)
    result['fp32_batch_logit_max_abs'] = fbl
    assert fbl <= 1e-4, result
    # Unchanged strict FP32 truncated-prefix vs full-context <=1e-3 gate.
    fp32_trunc = 0.
    with torch.no_grad():
        for r in fp32_rows:
            h = hidden(model, r, device)
            y = r['target_ids']
            for k in sorted(set([0, len(y) - 1])):
                x = torch.tensor([r['input_ids'] + y[:k]], device=device)
                dh = model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state[0, -1]
                a = logits_fp32(h[k])
                b = logits_fp32(dh)
                fp32_trunc = max(fp32_trunc, float((a - b).abs().max()))
    result['fp32_trunc_logit_max_abs'] = fp32_trunc
    assert fp32_trunc <= 1e-3, result
    before = probe(fp32_rows)
    merge()
    after = probe(fp32_rows)
    result['fp32_logit_max_abs'] = max(float((a[0] - b[0]).abs().max()) for a, b in zip(before, after))
    result['fp32_target_nll_max_abs'] = max(float((a[1] - b[1]).abs().max()) for a, b in zip(before, after))
    assert result['fp32_logit_max_abs'] <= 1e-4, result
    return result


def rl_group_step(
    model, params, mods, optimizer, sft_state, rows, tokenizer,
    device='cpu', max_new_tokens=128, seed=20261204, chunk=8192,
    check_causal=True, beta_sft=0.10, beta_b0=0.04, center_advantage=True,
    temperature=0.7, top_p=0.95, top_k=0,
):
    """Batched on-policy sampler, centered within-group advantage, rebalanced dual-reference
    (SFT + B0) exact full-vocab KL update, and separately timed ratified v4
    distributional + exact-zero-leakage causal parity checks.
    """
    import time
    from verifiers import score_row
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    policy = {n: p.detach().clone() for n, p in named.items()}
    start = time.monotonic()

    def restore(s):
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(s[n])

    gens = generate_batch(
        model, rows, tokenizer, device,
        max_new_tokens=max_new_tokens, do_sample=True, seed=seed,
        temperature=temperature, top_p=top_p, top_k=top_k,
    )
    if device == 'cuda':
        torch.cuda.synchronize()
    rollout_seconds = time.monotonic() - start
    vt = time.monotonic()
    batch = []
    for r, (out, raw, truncated) in zip(rows, gens):
        sc = score_row(raw, r, truncated=truncated)
        batch.append((r, out, raw, sc, truncated))
    ver_seconds = time.monotonic() - vt
    rewards = [sc['reward'] for _, _, _, sc, _ in batch]
    exact_count = sum(1 for _, _, _, sc, _ in batch if sc['exact'])
    mean_r = sum(rewards) / len(rewards)
    advantages = [rw - mean_r for rw in rewards] if center_advantage else list(rewards)
    pg_active = any(abs(a) > 1e-12 for a in advantages)

    rl_rows = [dict(r, target_ids=y) for r, y, _, _, _ in batch]
    rt = time.monotonic()
    restore(sft_state)
    with torch.no_grad():
        ref_sft, _, _ = hidden_batch(model, rl_rows, device)
        ref_sft = ref_sft.detach()
    with torch.no_grad(), disabled(mods):
        ref_b0, _, _ = hidden_batch(model, rl_rows, device)
        ref_b0 = ref_b0.detach()
    if device == 'cuda':
        torch.cuda.synchronize()
    ref_seconds = time.monotonic() - rt

    ut = time.monotonic()
    restore(policy)
    optimizer.zero_grad(set_to_none=True)
    h, ys, spans = hidden_batch(model, rl_rows, device)
    cw_list = []
    kw_sft_list = []
    kw_b0_list = []
    for adv, (_, t) in zip(advantages, spans):
        denom = max(t, 1) * len(batch)
        cw_list.append(torch.full((t,), adv / denom, device=device, dtype=torch.float32))
        kw_sft_list.append(torch.full((t,), beta_sft / denom, device=device, dtype=torch.float32))
        kw_b0_list.append(torch.full((t,), beta_b0 / denom, device=device, dtype=torch.float32))
    cw = torch.cat(cw_list)
    kw_sft = torch.cat(kw_sft_list)
    kw_b0 = torch.cat(kw_b0_list)
    loss, pg, kl_sft, kl_b0 = numerator_dual(h, ref_sft, ref_b0, model.get_output_embeddings().weight, ys, cw, kw_sft, kw_b0, chunk=chunk)
    assert torch.isfinite(loss)
    loss.backward()
    h_det = h.detach()
    del h, ref_sft, ref_b0, loss
    g = float(torch.nn.utils.clip_grad_norm_(params, 1.))
    assert math.isfinite(g) and all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
    if pg_active:
        assert g > 0
    if device == 'cuda':
        torch.cuda.synchronize()
    update_seconds = time.monotonic() - ut

    # Diagnostic ratified v4 parity checks timed separately (before optimizer.step while policy weights match h_det).
    ct = time.monotonic()
    components = []
    if check_causal:
        with torch.no_grad():
            for row, (off, t) in zip(rl_rows, spans):
                y = row['target_ids']
                p0 = len(row['input_ids']) - 1
                # 1) Exact bitwise zero causal non-leakage on identical-shape B=1 future-mutated forward.
                xf = torch.tensor([row['input_ids'] + y], device=device)
                xm = torch.tensor([row['input_ids'] + [((v + 17) % 1000) for v in y]], device=device)
                hf = model.model(input_ids=xf, attention_mask=torch.ones_like(xf), use_cache=False).last_hidden_state[0]
                hm0 = model.model(input_ids=xm, attention_mask=torch.ones_like(xm), use_cache=False).last_hidden_state[0, p0]
                same_len_mut = float((model.get_output_embeddings()(hf[p0]) - model.get_output_embeddings()(hm0)).abs().max())
                assert same_len_mut == 0.0, ('causal_leak', same_len_mut)
                # 2) Decoupled checks: (a) B=1 full vs B=1 truncated-prefix (KL <=0.005, max <=1.0);
                #    (b) batched right-padded vs B=1 full (KL <=0.015, max <=1.0).
                pchecks = []
                for k in sorted(set([0, t - 1])):
                    xp = torch.tensor([row['input_ids'] + y[:k]], device=device)
                    dh = model.model(input_ids=xp, attention_mask=torch.ones_like(xp), use_cache=False).last_hidden_state[0, -1]
                    a_single = model.get_output_embeddings()(hf[p0 + k])
                    b_trunc = model.get_output_embeddings()(dh)
                    a_batch = model.get_output_embeddings()(h_det[off + k])
                    lp_s = a_single.log_softmax(-1)
                    lp_t = b_trunc.log_softmax(-1)
                    lp_b = a_batch.log_softmax(-1)
                    err_p = float((a_single - b_trunc).abs().max())
                    nll_p = float((lp_s[y[k]] - lp_t[y[k]]).abs())
                    kl_p = float((lp_s.exp() * (lp_s - lp_t)).sum())
                    err_b = float((a_batch - a_single).abs().max())
                    kl_b = float((lp_b.exp() * (lp_b - lp_s)).sum())
                    assert abs(kl_p) <= .005 and err_p <= 1., ('b1_trunc', err_p, nll_p, kl_p)
                    assert abs(kl_b) <= .015 and err_b <= 1., ('b4_vs_b1', err_b, kl_b)
                    pchecks.append({
                        'offset': k, 'max_logits': err_p, 'target_logprob': nll_p,
                        'kl_full_to_prefix': kl_p, 'batch_max_logits': err_b,
                        'kl_batch_vs_single': kl_b, 'same_len_future_mut_max_logits': same_len_mut,
                    })
                components.append({'causal_prefix_checks': pchecks})
    if device == 'cuda':
        torch.cuda.synchronize()
    causal_check_seconds = time.monotonic() - ct
    st_t = time.monotonic()
    optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    update_seconds += time.monotonic() - st_t
    return dict(
        rollout_seconds=rollout_seconds,
        verifier_seconds=ver_seconds,
        reference_seconds=ref_seconds,
        update_seconds=update_seconds,
        causal_check_seconds=causal_check_seconds,
        reference_update_seconds=ref_seconds + update_seconds,
        prompt_tokens=sum(len(r['input_ids']) for r, _, _, _, _ in batch),
        tokens=sum(len(y) for _, y, _, _, _ in batch),
        eos_count=sum(not t for _, _, _, _, t in batch),
        truncated_count=sum(t for _, _, _, _, t in batch),
        rewards=rewards,
        advantages=advantages,
        pg_active=pg_active,
        exact_count=exact_count,
        beta_sft=beta_sft,
        beta_b0=beta_b0,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        center_advantage=center_advantage,
        gradient_norm=g,
        policy_numerator=float(pg),
        weighted_kl_sft=float(kl_sft),
        weighted_kl_b0=float(kl_b0),
        weighted_kl=float(kl_sft) + float(kl_b0),
        loss_components=components,
        parameter_delta_squared=sum(float((p.detach() - policy[n]).square().sum()) for n, p in named.items()),
        rollouts=[
            {'id': r['id'], 'kind': r['kind'], 'tokens': y, 'response': raw, 'reward': sc['reward'], 'exact': sc['exact'], 'valid': sc['valid'], 'truncated': t}
            for r, y, raw, sc, t in batch
        ],
    )
