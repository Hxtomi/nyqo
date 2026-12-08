"""Prospective GPU runner for PREREGISTRATION-v6.3 (frozen into FROZEN.json).

Default mode (--dry-plan, or no --execute) is 100% CPU-safe with ZERO GPU/Vast calls.
--execute fails closed without verified Daniel C1-v6.3 authorization (VAST_CREDIT_FLOOR_USD=8.00
+ cap headroom >= $8.60, cap <= $0.60, owned label prefix nyqo-v6.3-*, freeze/pool SHA256 pin
match), bound guard nonce, and an RTX 4090 GPU.

Training configuration (v6_3_light_reg):
  - LoRA RANK=8, ALPHA=4 (scale=0.5), 92 target linear modules, 2,998,272 FP32 params.
  - Restores v6.1 optimization strength: SFT peak LR = 6.0e-5 (40-step linear warmup, cosine
    decay to 6.0e-6), beta_kl_b0 = 0.12, with ONE single gentle regularization knob:
    weight_decay = 0.80 (decoupled AdamW on trainable LoRA A/B params only).
  - Saves C1-V6.3-SFT-adapter-mid.pt (50%), C1-V6.3-SFT-adapter-75.pt (75%), and
    C1-V6.3-SFT-adapter.pt (final), runs Stage 1.5 operational dev admission gate,
    Stage 3 eval persisting per-item ARC-E predictions to C1-V6.3-ARCE-PREDS-{tag}.jsonl,
    and Stage 4 non-aborting BF16+FP32 export parity across ALL trained adapters keeping
    ALL 8 unchanged v4 export_checks thresholds and always flushing C1-V6.3-EXPORT-PARITY.json.

ZERO blind-bank access; ZERO Vast rental/API calls.
"""
import argparse, json, math, os, random, time
from pathlib import Path

from c0 import (
    TOTAL_BUDGET_ENVELOPE_USD,
    PRIOR_SPENT_USD,
    REMAINING_BUDGET_USD,
    VAST_CREDIT_FLOOR_USD,
    PHASE_CAPS_USD,
    OWNED_LABEL_PREFIX,
    sha,
    read,
    write,
    verify_bundle,
)
from pool import (
    build_stratified_replay_schedule,
    summarize_replay_breakdown,
)

W = Path(__file__).parent
ARCE_PREDS_PATTERN = 'C1-V6.3-ARCE-PREDS-{tag}.jsonl'
SFT_LR_PEAK = 6e-5
SFT_LR_MIN = 6e-6
SFT_WARMUP_STEPS = 40
SFT_WEIGHT_DECAY = 0.80
BETA_KL_B0 = 0.12


def approval(path):
    a = json.loads(Path(path).read_text())
    phase = a.get('phase')
    if a.get('approved_by') != 'Daniel' or phase != 'C1-v6.3' or not a.get('approval_message_id'):
        raise ValueError('explicit Daniel C1-v6.3 approval required')
    if type(a.get('expires_at')) not in (int, float) or not math.isfinite(a['expires_at']) or not time.time() < a['expires_at']:
        raise ValueError('approval expired/missing expiry')
    if a.get('freeze_sha256') != sha(W / 'FROZEN.json') or a.get('pool_manifest_sha256') != sha(W / 'pool/SHA256SUMS'):
        raise ValueError('approval scope changed')
    if type(a.get('instance_id')) is not int or a['instance_id'] <= 0 or not a.get('label', '').startswith(OWNED_LABEL_PREFIX):
        raise ValueError('owned instance binding absent')
    prior = a.get('prior_spent_usd', PRIOR_SPENT_USD)
    cap = a.get('budget_usd', float('inf'))
    hourly = a.get('hourly_usd', float('inf'))
    phase_cap = PHASE_CAPS_USD['C1-v6.3']
    if (type(hourly) not in (int, float)
            or not math.isfinite(hourly)
            or not 0 < hourly <= 0.6
            or type(prior) not in (int, float)
            or not math.isfinite(prior)
            or prior < PRIOR_SPENT_USD - 1e-9
            or type(cap) not in (int, float)
            or not math.isfinite(cap)
            or not 0 < cap <= phase_cap + 1e-9
            or prior + cap > TOTAL_BUDGET_ENVELOPE_USD + 1e-9):
        raise ValueError('price/cumulative budget binding')
    credit = a.get('vast_credit_usd')
    if (type(credit) not in (int, float)
            or not math.isfinite(credit)
            or credit <= VAST_CREDIT_FLOOR_USD
            or credit < VAST_CREDIT_FLOOR_USD + cap - 1e-9):
        raise ValueError('vast credit floor + cap headroom not met (>= $8.60 required for $0.60 cap)')
    return a


def dry_plan():
    verify_bundle()
    return {
        'runner': 'c1_v6_3.py',
        'mode': 'c1_v6_3_sft',
        'dry_plan_only': True,
        'paid_execution_enabled': False,
        'gpu_hold': True,
        'provider_calls': 0,
        'preregistration': 'v6.3_rank8_alpha4_lr6e5_wd080_betakl012_light_reg_sft',
        'expected_phase': 'C1-v6.3',
        'expected_phase_cap_usd': PHASE_CAPS_USD['C1-v6.3'],
        'total_budget_envelope_usd': TOTAL_BUDGET_ENVELOPE_USD,
        'prior_spent_usd': PRIOR_SPENT_USD,
        'remaining_budget_usd': REMAINING_BUDGET_USD,
        'vast_credit_floor_usd': VAST_CREDIT_FLOOR_USD,
        'phase_caps_usd': dict(PHASE_CAPS_USD),
        'owned_label_prefix': OWNED_LABEL_PREFIX,
        'freeze_sha256': sha(W / 'FROZEN.json'),
        'pool_manifest_sha256': sha(W / 'pool/SHA256SUMS'),
        'lora_rank': 8,
        'lora_alpha': 4,
        'lora_scale': 0.5,
        'sft_lr_peak': SFT_LR_PEAK,
        'sft_lr_min': SFT_LR_MIN,
        'sft_warmup_steps': SFT_WARMUP_STEPS,
        'sft_weight_decay': SFT_WEIGHT_DECAY,
        'beta_kl_b0': BETA_KL_B0,
        'arce_preds_pattern': ARCE_PREDS_PATTERN,
        'stage3_arce_per_item_preds_pattern': ARCE_PREDS_PATTERN,
        'anti_flooding_invariants': {
            'replay_if_prose_share_max': 0.050,
            'replay_code_share_min': 0.115,
            'code_fenced_multidomain_share_of_code_min': 0.55,
            'max_single_code_op_share_of_code_max': 0.22,
            'replay_algo_arith_reasoning_share_min': 0.090,
            'max_rows_per_replay_op_max': 1600,
            'tool_row_share_min': 0.54,
            'short_2tok_replay_row_share_max': 0.15,
            'short_3tok_replay_row_share_max': 0.15,
        },
        'stage4_adapters': ['sft_mid', 'sft_75', 'sft'],
        'stage4_finish_all_adapters': True,
        'stage4_thresholds_unchanged_from_v4': True,
        'stage1_output_adapter': 'C1-V6.3-SFT-adapter.pt',
        'stage1_diagnostic_adapters': ['C1-V6.3-SFT-adapter-mid.pt', 'C1-V6.3-SFT-adapter-75.pt'],
    }


def build_rlvr_focus_pools(train_rows):
    """Partition train rlvr_focus rows into balanced strata for prospective C2-v6.3."""
    focus_tool_calls = [
        r for r in train_rows
        if r['kind'] == 'tool' and r['meta'].get('rlvr_focus') and r['meta'].get('action') == 'call'
    ]
    focus_tool_abstains = [
        r for r in train_rows
        if r['kind'] == 'tool' and r['meta'].get('rlvr_focus') and r['meta'].get('action') == 'abstain'
    ]
    focus_algo_code_replay = [
        r for r in train_rows
        if r['kind'] == 'replay' and r['meta'].get('rlvr_focus') and r['meta'].get('verifier') != 'instruction'
    ]
    focus_prose_replay = [
        r for r in train_rows
        if r['kind'] == 'replay' and r['meta'].get('rlvr_focus') and r['meta'].get('verifier') == 'instruction'
    ]
    return {
        'focus_tool_calls': focus_tool_calls,
        'focus_tool_abstains': focus_tool_abstains,
        'focus_algo_code_replay': focus_algo_code_replay,
        'focus_prose_replay': focus_prose_replay,
    }


def build_cont_sft_stream(train_rows, target_tokens, seed=20261211):
    """Build deterministic anti-flooding stratified active-token stream matching v6.3 bounds."""
    if target_tokens <= 0:
        raise ValueError('target_tokens must be positive')
    rng = random.Random(seed)
    tasks = [r for r in train_rows if r['kind'] == 'tool']
    replays = [r for r in train_rows if r['kind'] == 'replay']
    by_id = {r['id']: r for r in train_rows}

    rng.shuffle(tasks)
    task_target = int(round(target_tokens * 0.7425))
    replay_target = max(1, target_tokens - task_target)

    ids = []
    nt = 0
    idx = 0
    while nt < task_target:
        r = tasks[idx % len(tasks)]
        ids.append(r['id'])
        nt += r['active_target_tokens']
        idx += 1

    rp_ids, nr = build_stratified_replay_schedule(replays, rng, total_replay_target=replay_target)
    ids.extend(rp_ids)
    rng.shuffle(ids)
    total = nt + nr
    breakdown = summarize_replay_breakdown(ids, by_id, total)
    breakdown.update(
        total_tokens=total,
        task_tokens=nt,
        replay_tokens=nr,
        replay_share=nr / total,
        rows=len(ids),
    )
    return [by_id[rid] for rid in ids], breakdown


def format_arce_pred_record(row, scored):
    return {
        'item_id': scored['item_id'],
        'split': scored['split'],
        'winner': scored['winner'],
        'answerKey': row['answerKey'],
        'correct': bool(scored['correct']),
        'scores': [float(x) for x in scored['scores']],
        'protocol': scored['protocol'],
    }


def write_arce_preds(path, records):
    p = Path(path)
    with p.open('w') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
    return p


def measure_prose_bf16(model, prose_row, companion_row, device):
    """Non-destructive post-convergence BF16 parity diagnostic on prose probe.
    Never aborts on prose_bf16_kl > 0.005 or prose_bf16_nll > 0.020; restores exact
    original base weights & wrappers before returning.
    """
    import torch
    from trainer import MixedLoRA, hidden, hidden_batch, _trim_mem

    wrappers = []
    frob_sq = 0.0
    for n, q in list(model.named_modules()):
        if isinstance(q, MixedLoRA):
            a, b = n.rsplit('.', 1)
            wrappers.append((model.get_submodule(a), b, q))
            bf = q.B.detach().float()
            af = q.A.detach().float()
            frob_sq += (q.scale ** 2) * float(((bf.T @ bf) * (af @ af.T)).sum())

    head = model.get_output_embeddings()
    pos = sorted(set([0, len(prose_row['target_ids']) - 1]))
    y = torch.tensor([prose_row['target_ids'][k] for k in pos], device=device)

    with torch.no_grad():
        hb, _, spans = hidden_batch(model, [companion_row, prose_row], device)
        off, t = spans[1]
        hs = hidden(model, prose_row, device)
        vb = head(hb[off:off + t][pos]).float()
        vs = head(hs[pos]).float()
        lpb, lps = vb.log_softmax(-1), vs.log_softmax(-1)
        b_logit = float((vb - vs).abs().max())
        b_kl = float((lpb.exp() * (lpb - lps)).sum(-1).abs().max())
        nll_live = -lps[torch.arange(len(pos), device=device), y]
        prob_live = lps[torch.arange(len(pos), device=device), y].exp()
        del hb, hs, vb, lpb

        origs = [q.base.weight.detach().clone() for _, _, q in wrappers]
        for p_mod, l_name, q in wrappers:
            q.base.weight.copy_((q.base.weight.float() + q.scale * (q.B @ q.A)).to(q.base.weight.dtype))
            setattr(p_mod, l_name, q.base)
        hm = hidden(model, prose_row, device)
        vm = head(hm[pos]).float()
        lpm = vm.log_softmax(-1)
        nll_m = -lpm[torch.arange(len(pos), device=device), y]
        m_logit = float((vs - vm).abs().max())
        m_nll = float((nll_live - nll_m).abs().max())
        m_kl = float((lps.exp() * (lps - lpm)).sum(-1).abs().max())

        for (p_mod, l_name, q), o in zip(wrappers, origs):
            q.base.weight.copy_(o)
            setattr(p_mod, l_name, q)
        del origs, hm, vm, lpm
    _trim_mem()
    return {
        'probe_id': prose_row['id'],
        'adapter_delta_w_frob': round(math.sqrt(frob_sq), 6),
        'bf16_batch_logit_max_abs': b_logit,
        'bf16_batch_kl_max': b_kl,
        'bf16_logit_max_abs': m_logit,
        'bf16_kl_max': m_kl,
        'bf16_target_nll_max_abs': m_nll,
        'prose_bf16_kl': m_kl,
        'prose_bf16_nll': m_nll,
        'prose_bf16_kl_le_0_005': bool(m_kl <= 0.005),
        'prose_bf16_nll_le_0_020': bool(m_nll <= 0.020),
        'live_target_token_nll': [float(x) for x in nll_live],
        'live_target_token_prob': [float(x) for x in prob_live],
    }


def run_stage4_export_suite(
    adapter_specs, load_model_fn, standard_probes, prose_probe, device, out_path,
    prose_fn=None, export_fn=None,
):
    """Non-aborting Stage 4 multi-adapter export parity suite.

    Runs prose BF16 diagnostic + ALL 8 unchanged v4 BF16+FP32 export_checks gates
    on EVERY trained adapter in adapter_specs, NEVER skipping standard export_checks
    or subsequent adapters when an adapter trips prose_bf16_kl > 0.005 or
    prose_bf16_nll > 0.020. Flushes out_path after every adapter.
    """
    from trainer import export_checks as default_export_checks, _trim_mem

    prose_runner = measure_prose_bf16 if prose_fn is None else prose_fn
    export_runner = default_export_checks if export_fn is None else export_fn

    out_file = Path(out_path)
    results = {}
    evaluated = []

    for tag, adapter_path in adapter_specs:
        t0 = time.monotonic()
        model = load_model_fn(adapter_path)
        pdiag = prose_runner(model, prose_probe, standard_probes[0], device)
        prose_kl = float(pdiag.get('prose_bf16_kl', pdiag['bf16_kl_max']))
        prose_nll = float(pdiag.get('prose_bf16_nll', pdiag['bf16_target_nll_max_abs']))
        pdiag['prose_bf16_kl'] = prose_kl
        pdiag['prose_bf16_nll'] = prose_nll
        pdiag['prose_bf16_kl_le_0_005'] = bool(prose_kl <= 0.005)
        pdiag['prose_bf16_nll_le_0_020'] = bool(prose_nll <= 0.020)

        std_pass = True
        std_error = None
        parity = None
        try:
            parity = export_runner(model, standard_probes, device, check_bf16=True, extra_fp32_rows=[prose_probe])
        except AssertionError as exc:
            std_pass = False
            std_error = str(exc)

        results[tag] = {
            'adapter_path': str(adapter_path),
            'standard_probes': [r['id'] for r in standard_probes],
            'fp32_probes': [r['id'] for r in list(standard_probes) + [prose_probe]],
            'prose_bf16_kl': prose_kl,
            'prose_bf16_nll': prose_nll,
            'prose_bf16_kl_le_0_005': pdiag['prose_bf16_kl_le_0_005'],
            'prose_bf16_nll_le_0_020': pdiag['prose_bf16_nll_le_0_020'],
            'post_convergence_prose_bf16': pdiag,
            'parity': parity,
            'standard_8_v4_gates_pass': std_pass,
            'standard_error': std_error,
            'seconds': round(time.monotonic() - t0, 3),
        }
        evaluated.append(tag)
        del model
        _trim_mem()

        payload = {
            'preregistration': 'v6.3_rank8_alpha4_lr6e5_wd080_betakl012_light_reg_sft',
            'thresholds_unchanged_from_v4': True,
            'stage4_finish_all_adapters': True,
            'adapters_requested': [t for t, _ in adapter_specs],
            'adapters_evaluated': list(evaluated),
            'all_adapters_completed': len(evaluated) == len(adapter_specs),
            'all_standard_8_v4_gates_pass': all(results[t]['standard_8_v4_gates_pass'] for t in evaluated),
            'results': results,
        }
        out_file.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')

    return payload


def _eval_exposed_split(model, tok, rows, device, batch_size=16, max_new_tokens=128):
    from trainer import generate_batch
    from verifiers import score_row
    preds = []
    for k in range(0, len(rows), batch_size):
        chunk = rows[k:k + batch_size]
        outs = generate_batch(model, chunk, tok, device, max_new_tokens=max_new_tokens, do_sample=False)
        for r, (_, raw, trunc) in zip(chunk, outs):
            sc = score_row(raw, r, truncated=trunc)
            preds.append({'id': r['id'], 'family': r['family'], 'response': raw, 'truncated': trunc, 'score': sc})
    return preds


def _eval_arce_and_persist(model, tok, arc_rows, tag, device, batch_size=32):
    from scorers import arc_score_batch
    scored = arc_score_batch(model, tok, arc_rows, device=device, batch_size=batch_size)
    records = [format_arce_pred_record(r, sc) for r, sc in zip(arc_rows, scored)]
    out_path = W / ARCE_PREDS_PATTERN.format(tag=tag)
    write_arce_preds(out_path, records)
    acc = sum(1 for r in records if r['correct']) / len(records) if records else 0.0
    return {
        'items': len(records),
        'correct': sum(1 for r in records if r['correct']),
        'accuracy': acc,
        'preds_file': out_path.name,
        'preds_sha256': sha(out_path),
    }


def execute(base, auth, eval_dir=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trainer import RANK, ALPHA, attach, groups, group_step, generate_batch, _trim_mem
    from scorers import stage2_gate

    a = approval(auth)
    verify_bundle()

    write('WORKER-HEARTBEAT.json', {'nonce': a['guard_nonce'], 'instance_id': a['instance_id'], 'utc_epoch': time.time(), 'stage': 'starting'})
    if not torch.cuda.is_available():
        raise RuntimeError('C1-v6.3 requires approved GPU; CPU cannot masquerade as GPU execution')
    if not a.get('guard_nonce') or os.environ.get('NYQO_C0_GUARD_NONCE') != a.get('guard_nonce'):
        raise RuntimeError('external control guard not bound')
    if '4090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('wrong GPU class (RTX 4090 required)')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable')
    free, _total = torch.cuda.mem_get_info()
    if free < 22 * 1024 ** 3:
        raise RuntimeError('less than 22GiB free VRAM')

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261211)
    torch.cuda.manual_seed_all(20261211)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    for p in read('LEGACY-PINS.json')['model_files']:
        if p.get('tag') == 'b0' and sha(Path(base) / Path(p['path']).name) != p['expected']:
            raise ValueError('B0 pin mismatch')

    start = time.monotonic()
    initial_age = max(0.0, time.time() - a['contract_created_epoch'])
    spend_cap = a.get('stop_spend_upper_usd', PHASE_CAPS_USD['C1-v6.3'])
    deadline = a.get('deadline_s', 2400)

    def check(stage='running'):
        if initial_age + time.monotonic() - start >= deadline or torch.cuda.max_memory_reserved() > 18 * 1024 ** 3:
            raise RuntimeError('worker resource limit')
        hb = read('GUARD-HEARTBEAT.json')
        if hb.get('nonce') != a['guard_nonce'] or not 0 <= time.time() - hb.get('utc_epoch', 0) <= 45:
            raise RuntimeError('controller heartbeat stale')
        if not 0 <= hb.get('spent_upper_usd', float('inf')) < spend_cap:
            raise RuntimeError('budget reserve')
        write('WORKER-HEARTBEAT.json', {'nonce': a['guard_nonce'], 'instance_id': a['instance_id'], 'utc_epoch': time.time(), 'stage': stage})

    train_rows = [json.loads(l) for l in (W / 'pool/train.jsonl').read_text().splitlines()]
    dev_rows = [json.loads(l) for l in (W / 'pool/dev.jsonl').read_text().splitlines()]
    val_rows = [json.loads(l) for l in (W / 'pool/val.jsonl').read_text().splitlines()]
    by_train = {r['id']: r for r in train_rows}
    schedule = read('pool/schedule.json')

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).to('cuda').eval()
    params, mods = attach(m)
    assert RANK == 8 and ALPHA == 4 and len(mods) == 92 and sum(p.numel() for p in params) == 2998272

    arc_rows = None
    if eval_dir:
        arc_path = Path(eval_dir) / 'arc_e.jsonl'
        if arc_path.is_file():
            arc_rows = [json.loads(l) for l in arc_path.read_text().splitlines() if l.strip()]

    summary = {
        'mode': 'c1_v6_3_sft',
        'phase': a['phase'],
        'preregistration': 'v6.3_rank8_alpha4_lr6e5_wd080_betakl012_light_reg_sft',
        'sft_lr_peak': SFT_LR_PEAK,
        'sft_lr_min': SFT_LR_MIN,
        'sft_warmup_steps': SFT_WARMUP_STEPS,
        'sft_weight_decay': SFT_WEIGHT_DECAY,
        'beta_kl_b0': BETA_KL_B0,
        'eval': {},
    }
    check('stage0')

    # Stage 0: B0 baseline evaluation.
    b0_dev = _eval_exposed_split(m, tok, dev_rows, 'cuda')
    b0_val = _eval_exposed_split(m, tok, val_rows, 'cuda')
    summary['eval']['b0'] = {'dev_rows': len(b0_dev), 'val_rows': len(b0_val)}
    if arc_rows is not None:
        summary['eval']['b0']['arc_e'] = _eval_arce_and_persist(m, tok, arc_rows, 'b0', 'cuda')

    # Stage 1: Single-knob light-regularized SFT (lr_peak=6.0e-5 -> 6.0e-6, warmup=40, wd=0.80, beta_kl_b0=0.12).
    all_batches = list(groups((by_train[i] for i in schedule), 256))
    total_steps = len(all_batches)
    mid_step = total_steps // 2
    p75_step = (3 * total_steps) // 4
    warmup_steps = min(SFT_WARMUP_STEPS, max(1, total_steps // 20))
    opt = torch.optim.AdamW(params, lr=SFT_LR_PEAK, weight_decay=SFT_WEIGHT_DECAY, foreach=False)
    sft_t0 = time.monotonic()
    mid_path = W / 'C1-V6.3-SFT-adapter-mid.pt'
    p75_path = W / 'C1-V6.3-SFT-adapter-75.pt'
    for step, batch in enumerate(all_batches):
        if step % 16 == 0:
            check('stage1_sft')
        if step < warmup_steps:
            cur_lr = SFT_LR_PEAK * (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cur_lr = SFT_LR_MIN + 0.5 * (SFT_LR_PEAK - SFT_LR_MIN) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr
        group_step(m, mods, opt, batch, 'cuda', chunk=8192, normalization_tokens=256, microbatch_size=16, beta_kl_b0=BETA_KL_B0)
        if step + 1 == mid_step:
            torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, mid_path)
            summary['sft_mid_step'] = step + 1
            summary['sft_mid_adapter'] = mid_path.name
            summary['sft_mid_adapter_sha256'] = sha(mid_path)
        elif step + 1 == p75_step:
            torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, p75_path)
            summary['sft_75_step'] = step + 1
            summary['sft_75_adapter'] = p75_path.name
            summary['sft_75_adapter_sha256'] = sha(p75_path)
    torch.cuda.synchronize()
    summary['stage1_sft_seconds'] = round(time.monotonic() - sft_t0, 2)
    summary['sft_total_steps'] = total_steps
    sft_state = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    sft_path = W / 'C1-V6.3-SFT-adapter.pt'
    torch.save({n: p.detach().cpu() for n, p in sft_state.items()}, sft_path)
    summary['sft_adapter'] = sft_path.name
    summary['sft_adapter_sha256'] = sha(sft_path)

    # Stage 1.5: Operational dev admission gate.
    check('stage1_5_admission')
    sft_dev_preds = _eval_exposed_split(m, tok, dev_rows, 'cuda')
    dev_rng = random.Random(20261211)
    var_rows = list(dev_rows)
    dev_rng.shuffle(var_rows)
    var_rows = var_rows[:32]
    rollout_groups = []
    for idx, r in enumerate(var_rows):
        outs = generate_batch(m, [r] * 4, tok, 'cuda', max_new_tokens=128, do_sample=True, seed=20261211 + idx * 4, temperature=0.7, top_p=0.95, top_k=0)
        rollout_groups.append({'id': r['id'], 'responses': [o[1] for o in outs], 'truncated': [o[2] for o in outs]})
    gate = stage2_gate(dev_rows, sft_dev_preds, rollout_groups)
    write('C1-V6.3-STAGE2-GATE.json', gate)
    summary['stage2_gate'] = gate

    # Stage 3 eval on SFT.
    sft_val_preds = _eval_exposed_split(m, tok, val_rows, 'cuda')
    summary['eval']['sft'] = {'dev_rows': len(sft_dev_preds), 'val_rows': len(sft_val_preds)}
    if arc_rows is not None:
        summary['eval']['sft']['arc_e'] = _eval_arce_and_persist(m, tok, arc_rows, 'sft', 'cuda')

    # Stage 4: Non-aborting BF16+FP32 export parity across mid, 75%, and final adapters.
    trained_adapters = [('sft_mid', mid_path), ('sft_75', p75_path), ('sft', sft_path)]
    del m, params, mods, sft_state
    torch.cuda.empty_cache()
    _trim_mem()

    probe_call = next(r for r in train_rows if r['family'] == 'tool:ticket:direct' and r['meta']['action'] == 'call')
    probe_rep = next(r for r in train_rows if r['family'] == 'replay:add')
    probe_prose = next(r for r in train_rows if r['family'] == 'replay:if_prose_kw')

    def load_for_parity(adapter_path):
        check('stage4_export_parity')
        mdl = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation='sdpa',
        ).to('cuda').eval()
        attach(mdl)
        sd = torch.load(adapter_path, map_location='cuda', weights_only=True)
        with torch.no_grad():
            for n, p in mdl.named_parameters():
                if n in sd:
                    p.copy_(sd[n])
        return mdl

    parity_summary = run_stage4_export_suite(
        trained_adapters, load_for_parity, [probe_call, probe_rep], probe_prose,
        'cuda', W / 'C1-V6.3-EXPORT-PARITY.json',
    )
    summary['stage4_export_parity'] = parity_summary
    summary['seconds'] = round(time.monotonic() - start, 2)
    write('C1-V6.3-SUMMARY.json', summary)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dry-plan', action='store_true')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--authorization', default=str(W / 'C0-AUTHORIZATION.json'))
    p.add_argument('--base')
    p.add_argument('--eval-dir', default=None)
    args = p.parse_args()
    if args.execute:
        execute(args.base, args.authorization, eval_dir=args.eval_dir)
    else:
        print(json.dumps(dry_plan(), indent=2))
