"""C1-v6.3 Seed-1 (20261211) Single-Knob Light-Regularized SFT-Only GPU Driver (v6_3_light_reg).

Strictly Stage 0 + Stage 1 SFT (rank=8, alpha=4, scale=0.5, lr_peak=6.0e-5 -> 6.0e-6, warmup_steps=40,
weight_decay=0.80 on trainable LoRA A/B params only, beta_kl_b0=0.12)
-> saves C1-V6.3-SFT-adapter-mid.pt (50%), C1-V6.3-SFT-adapter-75.pt (75%), and
C1-V6.3-SFT-adapter.pt (final), Stage 1.5 STAGE2-ADMISSION diagnostic (NO Stage 2 RLVR/CONT-SFT),
Stage 3 full exposed dev eval (pool/dev, pool/val, ARC-E with per-item C1-V6.3-ARCE-PREDS-{tag}.jsonl,
tool_call, IFEval, and MBPP+ GPU generation only for local laptop bwrap verification),
and Stage 4 full 8 unchanged v4 BF16+FP32 export_checks + prose_bf16_kl/nll across all 3 adapters.

Never rents. Default is CPU-safe dry plan only. --execute fails closed without verified
Daniel C1-v6.3 approval (<= $0.60 cap, <= $0.50 early reserve, Vast credit >= $8.60 = $8.00 floor + $0.60 cap),
bound guard nonce, and an RTX 4090 GPU.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import c0
import c1_v6_3

W = Path(__file__).parent
VAST_CREDIT_FLOOR_USD = c0.VAST_CREDIT_FLOOR_USD  # 8.00
HARD_CAP_USD = 0.60
EARLY_SPEND_RESERVE_USD = 0.50
WORK_STOP_SECONDS = 3600

MBPP_INSTRUCTION = (
    'Please provide a self-contained Python script that solves the following problem in a '
    'markdown code block:\n```\n{prompt}\n```\n'
)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(rel):
    return json.loads((W / rel).read_text())


def write_json(rel, obj):
    p = W / rel
    tmp = p.with_name('.' + p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)


def write_jsonl(rel, rows):
    p = W / rel
    tmp = p.with_name('.' + p.name + '.tmp')
    tmp.write_text('\n'.join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows) + '\n')
    os.replace(tmp, p)


def verify_bundle():
    c1_v6_3.verify_bundle()
    dev_pins = read_json('dev_benchmarks/DEV-BENCHMARKS-SHA256.json')
    for fn, h in dev_pins['files'].items():
        if sha(W / 'dev_benchmarks' / fn) != h:
            raise ValueError('dev benchmark changed: ' + fn)
    c1_frozen_path = W / 'C1-V6.3-FROZEN.json'
    if c1_frozen_path.exists():
        for rel, h in json.loads(c1_frozen_path.read_text()).items():
            if sha(W / rel) != h:
                raise ValueError('C1-v6.3 frozen file changed: ' + rel)


def lr_lambda_factory(total_steps, warmup_steps=40, min_ratio=0.1):
    def fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    return fn


def plan():
    verify_bundle()
    manifest = read_json('C1-V6.3-MANIFEST.json')
    return {
        'scope': 'C1-v6.3 Seed-1 Single-Knob Light-Regularized SFT-Only (rank=8, alpha=4, scale=0.5, lr=6.0e-5->6.0e-6, warmup=40, wd=0.80, beta_kl_b0=0.12) + STAGE2-ADMISSION diagnostic (no Stage 2 RLVR/CONT-SFT) + full exposed dev eval (per-item C1-V6.3-ARCE-PREDS-{tag}.jsonl + MBPP+ gen-only for local bwrap) + unchanged v4 BF16+FP32 export parity across mid/75%/final adapters',
        'phase': 'C1-v6.3',
        'stage1_only': True,
        'rlvr_enabled': False,
        'cont_sft_enabled': False,
        'approval_present': (W / 'C1-V6.3-AUTHORIZATION.json').exists(),
        'v6_3_freeze_sha256': sha(W / 'FROZEN.json'),
        'c1_v6_3_manifest_sha256': sha(W / 'C1-V6.3-MANIFEST.json'),
        'v6_3_pool_manifest_sha256': sha(W / 'pool/SHA256SUMS'),
        'dev_benchmarks_sha256': sha(W / 'dev_benchmarks/DEV-BENCHMARKS-SHA256.json'),
        'vast_credit_floor_usd': VAST_CREDIT_FLOOR_USD,
        'hard_cap_usd': HARD_CAP_USD,
        'early_spend_reserve_usd': EARLY_SPEND_RESERVE_USD,
        'manifest': manifest,
        'paid_execution_enabled': False,
    }


def approval(path):
    a = c1_v6_3.approval(path)
    if a.get('c1_v6_3_manifest_sha256') != sha(W / 'C1-V6.3-MANIFEST.json'):
        raise ValueError('C1-v6.3 manifest scope changed')
    return a


def normalize_ids(encoded):
    if hasattr(encoded, 'ids'):
        encoded = encoded.ids
    elif hasattr(encoded, 'input_ids'):
        inner = encoded['input_ids']
        encoded = inner.ids if hasattr(inner, 'ids') else inner
    if isinstance(encoded, list) and encoded and hasattr(encoded[0], 'ids'):
        encoded = encoded[0].ids
    return [int(t) for t in encoded]


def mbpp_prompt(task):
    body = task['prompt'].strip()
    if not body.startswith('"""'):
        tests = task.get('test_list') or []
        if not tests or not str(tests[0]).strip().startswith('assert'):
            raise ValueError('MBPP+ row has no first test assertion')
        body = '"""\n%s\n%s\n"""' % (body, str(tests[0]).strip())
    return MBPP_INSTRUCTION.format(prompt=body)


def generate_ids_batch(model, id_lists, tok, device, max_new_tokens=128, batch_size=16,
                       pad_id=0, eos_id=7, check_fn=None, stage_label='gen'):
    import torch
    from eval import ifeval210_reproduction as ife

    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    outputs = [None] * len(id_lists)
    k = 0
    while k < len(order):
        if check_fn is not None:
            check_fn(f'{stage_label}:{k}/{len(order)}')
        eff_bsz = min(batch_size, 8) if len(id_lists[order[min(k + batch_size - 1, len(order) - 1)]]) > 512 else batch_size
        chunk_idx = order[k:k + eff_bsz]
        k += len(chunk_idx)
        prompts = [id_lists[i] for i in chunk_idx]
        ml = max(len(p) for p in prompts)
        cap = min(max_new_tokens, 4096 - ml)
        if cap <= 0:
            raise ValueError(f'Prompt length {ml} exceeds 4096 context window')
        x = torch.tensor([[pad_id] * (ml - len(p)) + p for p in prompts], device=device, dtype=torch.long)
        am = torch.tensor([[0] * (ml - len(p)) + [1] * len(p) for p in prompts], device=device, dtype=torch.long)
        with torch.inference_mode():
            gen = model.generate(
                input_ids=x, attention_mask=am, do_sample=False, num_beams=1,
                max_new_tokens=cap, eos_token_id=eos_id, pad_token_id=pad_id,
                use_cache=True, temperature=None, top_p=None, top_k=None,
            )[:, ml:]
        for bi, orig_i in enumerate(chunk_idx):
            seq = gen[bi].tolist()
            if eos_id in seq:
                end = seq.index(eos_id)
                toks = seq[:end + 1]
                truncated = False
            else:
                toks = seq
                truncated = True
            resp = ife.extract_response(tok, toks, eos=eos_id)
            outputs[orig_i] = {
                'generated_token_ids': toks,
                'n_generated': len(toks),
                'terminated_eos': not truncated,
                'truncated': truncated,
                'response': resp,
            }
        del x, am, gen
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return outputs


def _score_subset(pairs):
    tools_v = calls_e = abst_e = false_c = rep_e = 0
    n_tools = n_calls = n_abst = n_rep = 0
    for r, res in pairs:
        if r['kind'] == 'tool':
            n_tools += 1
            tools_v += int(res['valid'])
            if r['meta']['action'] == 'call':
                n_calls += 1
                calls_e += int(res['exact'])
            else:
                n_abst += 1
                abst_e += int(res['exact'])
                false_c += int(res['false_call'])
        else:
            n_rep += 1
            rep_e += int(res['exact'])
    return {
        'counts': {'total': len(pairs), 'tool': n_tools, 'call': n_calls, 'abstain': n_abst, 'replay': n_rep},
        'correct': {'schema': tools_v, 'call_success': calls_e, 'abstention': abst_e, 'false_call': false_c, 'general_success': rep_e},
        'rates': {
            'schema': tools_v / n_tools if n_tools else 0.0,
            'call_success': calls_e / n_calls if n_calls else 0.0,
            'abstention': abst_e / n_abst if n_abst else 0.0,
            'false_call': false_c / n_abst if n_abst else 0.0,
            'general_success': rep_e / n_rep if n_rep else 0.0,
        },
    }


def score_pool_rows(rows, preds):
    from verifiers import score_row
    pairs = [(r, score_row(p['response'], r, truncated=p['truncated'])) for r, p in zip(rows, preds)]
    by_comp = {}
    for r, res in pairs:
        by_comp.setdefault(r['connected_component'], []).append((r, res))
    comp_summary = {}
    for cid, xs in sorted(by_comp.items()):
        k = xs[0][0]['kind']
        if k == 'tool':
            cs = [x for x in xs if x[0]['meta']['action'] == 'call']
            ab = [x for x in xs if x[0]['meta']['action'] == 'abstain']
            comp_summary[cid] = {
                'kind': 'tool', 'rows': len(xs), 'legacy_v4': bool(xs[0][0]['meta'].get('legacy_v4')),
                'schema': sum(v['valid'] for _, v in xs) / len(xs),
                'call_success': sum(v['exact'] for _, v in cs) / len(cs) if cs else None,
                'abstention': sum(v['exact'] for _, v in ab) / len(ab) if ab else None,
                'false_call': sum(v['false_call'] for _, v in ab) / len(ab) if ab else None,
            }
        else:
            comp_summary[cid] = {
                'kind': 'replay', 'rows': len(xs), 'legacy_v4': bool(xs[0][0]['meta'].get('legacy_v4')),
                'general_success': sum(v['exact'] for _, v in xs) / len(xs),
            }
    out = _score_subset(pairs)
    out['legacy_v4'] = _score_subset([(r, res) for r, res in pairs if r['meta'].get('legacy_v4')])
    out['v5_new'] = _score_subset([(r, res) for r, res in pairs if not r['meta'].get('legacy_v4')])
    out['component_metrics'] = comp_summary
    return out


def select_stratified_dev_variance_prompts(dev_rows):
    by_comp = {}
    for r in dev_rows:
        by_comp.setdefault(r['connected_component'], []).append(r)
    tool_comps = sorted(c for c, xs in by_comp.items() if xs[0]['kind'] == 'tool')
    rep_comps = sorted(c for c, xs in by_comp.items() if xs[0]['kind'] == 'replay')
    chosen = []
    for idx, c in enumerate(tool_comps):
        calls = [r for r in by_comp[c] if r['meta']['action'] == 'call']
        absts = [r for r in by_comp[c] if r['meta']['action'] == 'abstain']
        n_c = 2 if idx == len(tool_comps) - 1 else 3
        chosen.extend(calls[:n_c])
        chosen.extend(absts[:2])
    for c in rep_comps:
        chosen.extend(by_comp[c][:4])
    assert len(chosen) == 64, len(chosen)
    return chosen


def execute(base_b0, auth_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trainer import (
        RANK, ALPHA, DEFAULT_BETA_KL_B0, DEFAULT_SFT_WEIGHT_DECAY,
        attach, groups, group_step, generate_batch,
    )
    from scorers import arc_score_batch, ifeval as score_ifeval, stage2_gate
    from eval import ifeval210_reproduction as ife
    from eval.composite_v2 import toolcall_pool as tc_pool

    a = approval(auth_path)
    verify_bundle()
    manifest = read_json('C1-V6.3-MANIFEST.json')
    os.environ.setdefault('NLTK_DATA', str(W / 'nltk_data'))

    write_json('WORKER-HEARTBEAT.json', {
        'nonce': a['guard_nonce'], 'instance_id': a['instance_id'],
        'utc_epoch': time.time(), 'stage': 'starting',
    })
    if not torch.cuda.is_available():
        raise RuntimeError('C1-v6.3 requires approved RTX 4090 GPU')
    if os.environ.get('NYQO_C1_V6_3_GUARD_NONCE') != a.get('guard_nonce') or not a.get('guard_nonce'):
        raise RuntimeError('guard nonce mismatch')
    if '4090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('wrong GPU class: ' + torch.cuda.get_device_name(0))
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable')
    free, _total = torch.cuda.mem_get_info()
    if free < 22 * 1024 ** 3:
        raise RuntimeError(f'less than 22 GiB free VRAM ({free / 1024**3:.2f} GiB)')

    seed = int(manifest['seed'])
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    import causal_conv1d as _cc1d
    cc_ver = getattr(_cc1d, '__version__', 'unknown')
    assert hasattr(_cc1d, 'causal_conv1d_fn') and hasattr(_cc1d, 'causal_conv1d_update')

    for p in read_json('LEGACY-PINS.json')['model_files']:
        if p.get('tag') == 'b0':
            if sha(Path(base_b0) / Path(p['path']).name) != p['expected']:
                raise ValueError('B0 pin mismatch: ' + p['name'])

    start = time.monotonic()
    initial_age = max(0.0, time.time() - a['contract_created_epoch'])

    def check(stage='running'):
        elapsed = initial_age + time.monotonic() - start
        if elapsed >= WORK_STOP_SECONDS:
            raise RuntimeError(f'worker wall reserve reached ({elapsed:.1f}s >= {WORK_STOP_SECONDS}s)')
        if torch.cuda.max_memory_reserved() > 18 * 1024 ** 3:
            raise RuntimeError(f'VRAM reserved exceeded 18 GiB ({torch.cuda.max_memory_reserved()/1024**3:.2f} GiB)')
        hb = read_json('GUARD-HEARTBEAT.json')
        if hb.get('nonce') != a['guard_nonce']:
            raise RuntimeError('controller heartbeat nonce mismatch')
        if not 0 <= time.time() - hb.get('utc_epoch', 0) <= 300:
            raise RuntimeError('controller heartbeat stale')
        if not 0 <= hb.get('spent_upper_usd', float('inf')) < EARLY_SPEND_RESERVE_USD:
            raise RuntimeError(f'spend reserve reached ({hb.get("spent_upper_usd")})')
        write_json('WORKER-HEARTBEAT.json', {
            'nonce': a['guard_nonce'], 'instance_id': a['instance_id'],
            'utc_epoch': time.time(), 'stage': stage,
        })

    check('loading_data')
    train_rows = [json.loads(l) for l in (W / 'pool/train.jsonl').read_text().splitlines()]
    by_id = {r['id']: r for r in train_rows}
    schedule = read_json('pool/schedule.json')
    dev_rows = [json.loads(l) for l in (W / 'pool/dev.jsonl').read_text().splitlines()]
    val_rows = [json.loads(l) for l in (W / 'pool/val.jsonl').read_text().splitlines()]
    arc_dev = [json.loads(l) for l in (W / 'dev_benchmarks/arc_easy_dev.jsonl').read_text().splitlines()]
    ifeval_dev = [json.loads(l) for l in (W / 'dev_benchmarks/ifeval_dev.jsonl').read_text().splitlines()]
    mbpp_dev = [json.loads(l) for l in (W / 'dev_benchmarks/mbpp_plus_dev.jsonl').read_text().splitlines()]
    tc_dev = [json.loads(l) for l in (W / 'dev_benchmarks/tool_call_dev.jsonl').read_text().splitlines()]

    tok = AutoTokenizer.from_pretrained(base_b0, local_files_only=True)
    ifeval_id_lists = [normalize_ids(ife.generation_input(tok, it['payload']['prompt'])[0]) for it in ifeval_dev]
    mbpp_id_lists = [normalize_ids(ife.generation_input(tok, mbpp_prompt(it['payload']))[0]) for it in mbpp_dev]
    tc_native_ids = [normalize_ids(tok(tc_pool.render_native(tok, it['payload']), add_special_tokens=False)) for it in tc_dev]
    tc_json_ids = [normalize_ids(tok(tc_pool.render_json(tok, it['payload']), add_special_tokens=False)) for it in tc_dev]
    dev_id_lists = [r['input_ids'] for r in dev_rows]
    val_id_lists = [r['input_ids'] for r in val_rows]

    def load_b0_bf16():
        return AutoModelForCausalLM.from_pretrained(
            base_b0, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation='sdpa',
        ).to('cuda').eval()

    eval_summary = {}

    def eval_arce_with_persist(tag, model_obj):
        torch.cuda.empty_cache()
        check(f'eval_{tag}_arc')
        ta0 = time.monotonic()
        arc_res = arc_score_batch(model_obj, tok, arc_dev, device='cuda', batch_size=8)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        records = [c1_v6_3.format_arce_pred_record(row, sc) for row, sc in zip(arc_dev, arc_res)]
        arce_path = W / c1_v6_3.ARCE_PREDS_PATTERN.format(tag=tag)
        c1_v6_3.write_arce_preds(arce_path, records)
        arc_ok = sum(1 for x in records if x['correct'])
        return {
            'protocol': 'C', 'n': len(records), 'correct': arc_ok,
            'accuracy': arc_ok / len(records),
            'preds_file': arce_path.name,
            'preds_sha256': sha(arce_path),
            'seconds': round(time.monotonic() - ta0, 2),
        }

    def run_eval_suite(tag, model_obj, full_benchmarks=True, persist_arce=True, reuse_dev_preds=None):
        t_ev0 = time.monotonic()
        res = {'tag': tag}
        if reuse_dev_preds is not None:
            dev_preds = reuse_dev_preds
        else:
            dev_outs = generate_ids_batch(model_obj, dev_id_lists, tok, 'cuda', max_new_tokens=128, batch_size=16,
                                          check_fn=check, stage_label=f'eval_{tag}_dev')
            dev_preds = [
                {'id': r['id'], 'family': r['family'], 'response': o['response'],
                 'truncated': o['truncated'], 'n_generated': o['n_generated']}
                for r, o in zip(dev_rows, dev_outs)
            ]
            write_jsonl(f'C1-V6.3-DEV-PREDS-{tag}.jsonl', dev_preds)
        res['pool_dev'] = score_pool_rows(dev_rows, dev_preds)

        val_outs = generate_ids_batch(model_obj, val_id_lists, tok, 'cuda', max_new_tokens=128, batch_size=16,
                                      check_fn=check, stage_label=f'eval_{tag}_val')
        val_preds = [
            {'id': r['id'], 'family': r['family'], 'response': o['response'],
             'truncated': o['truncated'], 'n_generated': o['n_generated']}
            for r, o in zip(val_rows, val_outs)
        ]
        write_jsonl(f'C1-V6.3-VAL-PREDS-{tag}.jsonl', val_preds)
        res['pool_val'] = score_pool_rows(val_rows, val_preds)

        if persist_arce or full_benchmarks:
            res['arc_easy_dev'] = eval_arce_with_persist(tag, model_obj)

        if full_benchmarks:
            tt0 = time.monotonic()
            nat_outs = generate_ids_batch(model_obj, tc_native_ids, tok, 'cuda', max_new_tokens=512, batch_size=16,
                                          check_fn=check, stage_label=f'eval_{tag}_tc_nat')
            js_outs = generate_ids_batch(model_obj, tc_json_ids, tok, 'cuda', max_new_tokens=512, batch_size=16,
                                         check_fn=check, stage_label=f'eval_{tag}_tc_json')
            nat_ok = js_ok = abst_nat_ok = abst_js_ok = n_abst = 0
            tc_records = []
            for it, no, jo in zip(tc_dev, nat_outs, js_outs):
                ns = tc_pool.score_native_item(it['payload'], no['response'])
                js = tc_pool.score_json_item(it['payload'], jo['response'])
                nat_ok += int(ns['correct'])
                js_ok += int(js['correct'])
                if it['payload']['abstain']:
                    n_abst += 1
                    abst_nat_ok += int(ns['correct'])
                    abst_js_ok += int(js['correct'])
                tc_records.append({
                    'item_id': it['item_id'], 'abstain': it['payload']['abstain'],
                    'native_response': no['response'], 'native_correct': bool(ns['correct']), 'native_truncated': no['truncated'],
                    'json_response': jo['response'], 'json_correct': bool(js['correct']), 'json_truncated': jo['truncated'],
                })
            write_jsonl(f'C1-V6.3-TOOLCALL-GEN-{tag}.jsonl', tc_records)
            res['tool_call_dev'] = {
                'n': len(tc_dev), 'n_abstain': n_abst,
                'native_correct': nat_ok, 'native_accuracy': nat_ok / len(tc_dev),
                'abstention_native_correct': abst_nat_ok, 'abstention_native_accuracy': abst_nat_ok / n_abst,
                'json_correct': js_ok, 'json_accuracy': js_ok / len(tc_dev),
                'abstention_json_correct': abst_js_ok, 'abstention_json_accuracy': abst_js_ok / n_abst,
                'seconds': round(time.monotonic() - tt0, 2),
            }

            ti0 = time.monotonic()
            ife_outs = generate_ids_batch(model_obj, ifeval_id_lists, tok, 'cuda', max_new_tokens=2048, batch_size=16,
                                          check_fn=check, stage_label=f'eval_{tag}_ifeval')
            strict_ok = loose_ok = eos_n = 0
            ife_records = []
            for it, o in zip(ifeval_dev, ife_outs):
                sc = score_ifeval(it['payload'], o['response'])
                s_ok = bool(sc['strict']['follow_all_instructions'])
                l_ok = bool(sc['loose']['follow_all_instructions'])
                strict_ok += int(s_ok)
                loose_ok += int(l_ok)
                eos_n += int(o['terminated_eos'])
                ife_records.append({
                    'item_id': it['item_id'], 'key': it['payload']['key'],
                    'response': o['response'], 'n_generated': o['n_generated'],
                    'terminated_eos': o['terminated_eos'], 'strict': s_ok, 'loose': l_ok,
                })
            write_jsonl(f'C1-V6.3-IFEVAL-GEN-{tag}.jsonl', ife_records)
            res['ifeval_dev'] = {
                'n': len(ifeval_dev), 'strict_correct': strict_ok, 'strict_accuracy': strict_ok / len(ifeval_dev),
                'loose_correct': loose_ok, 'loose_accuracy': loose_ok / len(ifeval_dev),
                'eos_count': eos_n, 'seconds': round(time.monotonic() - ti0, 2),
            }

            tm0 = time.monotonic()
            mbpp_outs = generate_ids_batch(model_obj, mbpp_id_lists, tok, 'cuda', max_new_tokens=512, batch_size=16,
                                           check_fn=check, stage_label=f'eval_{tag}_mbpp')
            mbpp_records = [
                {
                    'item_id': it['item_id'], 'task_id': it['payload']['task_id'],
                    'content_sha256': it['content_sha256'], 'response': o['response'],
                    'n_generated': o['n_generated'], 'terminated_eos': o['terminated_eos'],
                }
                for it, o in zip(mbpp_dev, mbpp_outs)
            ]
            write_jsonl(f'C1-V6.3-MBPP-GEN-{tag}.jsonl', mbpp_records)
            res['mbpp_plus_dev'] = {
                'n': len(mbpp_dev), 'eos_count': sum(1 for x in mbpp_records if x['terminated_eos']),
                'gen_seconds': round(time.monotonic() - tm0, 2),
                'scoring_status': 'PENDING_LOCAL_LAPTOP_BWRAP_VERIFICATION',
                'completions_file': f'C1-V6.3-MBPP-GEN-{tag}.jsonl',
            }

        res['eval_wall_seconds'] = round(time.monotonic() - t_ev0, 2)
        eval_summary[tag] = res
        write_json('C1-V6.3-EVAL-SUMMARY.json', eval_summary)
        sel_call = res['pool_val']['legacy_v4']['correct']['call_success']
        sel_tot = res['pool_val']['legacy_v4']['counts']['call']
        arc_s = f" arc={res['arc_easy_dev']['correct']}/1162" if 'arc_easy_dev' in res else ''
        extra = (
            f" ifeval={res['ifeval_dev']['strict_correct']}/279 tc_nat={res['tool_call_dev']['native_correct']}/150"
            if full_benchmarks else ''
        )
        print(
            f"[EVAL {tag}] dev_call={res['pool_dev']['rates']['call_success']:.3f} dev_abst={res['pool_dev']['rates']['abstention']:.3f} "
            f"dev_rep={res['pool_dev']['rates']['general_success']:.3f} val_sel_call={sel_call}/{sel_tot}{arc_s}{extra} ({res['eval_wall_seconds']}s)",
            flush=True,
        )
        return res

    # =========================================================================
    # STAGE 0: Preflight left-pad parity + B0 on v6.3 pool/dev, pool/val, & ARC-E per-item
    # =========================================================================
    print('[STAGE 0] Preflight left-pad parity & B0 baseline (pool/dev, pool/val, ARC-E per-item)...', flush=True)
    m_b0 = load_b0_bf16()
    check('stage0_parity')
    p4_ids = ifeval_id_lists[:4]
    ml4 = max(len(p) for p in p4_ids)
    x4 = torch.tensor([[0] * (ml4 - len(p)) + p for p in p4_ids], device='cuda', dtype=torch.long)
    am4 = torch.tensor([[0] * (ml4 - len(p)) + [1] * len(p) for p in p4_ids], device='cuda', dtype=torch.long)
    with torch.inference_mode():
        lb4 = m_b0(input_ids=x4, attention_mask=am4, use_cache=False).logits[:, -1, :].float()
        kl_lp_max = 0.0
        l_lp_max = 0.0
        for i, p in enumerate(p4_ids):
            x1 = torch.tensor([p], device='cuda', dtype=torch.long)
            l1 = m_b0(input_ids=x1, attention_mask=torch.ones_like(x1), use_cache=False).logits[0, -1, :].float()
            lpb = lb4[i].log_softmax(-1)
            lp1 = l1.log_softmax(-1)
            kl_lp_max = max(kl_lp_max, float((lpb.exp() * (lpb - lp1)).sum().abs()))
            l_lp_max = max(l_lp_max, float((lb4[i] - l1).abs().max()))
    assert kl_lp_max <= 0.015 and l_lp_max <= 1.0, (kl_lp_max, l_lp_max)
    print(f'[PARITY] IFEval B=4 vs B=1 left-pad prefill: kl={kl_lp_max:.2e} (<=0.015), max_logit={l_lp_max:.4f} (<=1.0)', flush=True)

    run_eval_suite('b0', m_b0, full_benchmarks=False, persist_arce=True)
    del m_b0
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 1: Full 1.02M-Token Native Norm-Bounded Surgical SFT (Option 6.2A)
    #          (rank=8, alpha=4, scale=0.5, lr_peak=3.5e-5->3.5e-6, wd=0.05, beta_kl_b0=0.20)
    # =========================================================================
    beta_kl_b0 = float(manifest['sft']['beta_kl_b0'])
    weight_decay = float(manifest['sft']['weight_decay'])
    assert abs(beta_kl_b0 - 0.12) < 1e-12 and abs(DEFAULT_BETA_KL_B0 - 0.12) < 1e-12
    assert abs(weight_decay - 0.80) < 1e-12 and abs(DEFAULT_SFT_WEIGHT_DECAY - 0.80) < 1e-12
    assert abs(float(manifest["sft"]["lr_peak"]) - 6e-5) < 1e-12 and int(manifest["sft"]["warmup_steps"]) == 40
    print(
        f"[STAGE 1] Starting full 1.02M-token native norm-bounded surgical SFT "
        f"(rank=8, alpha=4, scale=0.5, lr={manifest['sft']['lr_peak']}->{manifest['sft']['lr_min']}, "
        f"wd={weight_decay}, beta_kl_b0={beta_kl_b0}, {manifest['sft']['groups']} groups)...",
        flush=True,
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    m = load_b0_bf16()
    params, mods = attach(m)
    assert RANK == 8 and ALPHA == 4 and mods[0].scale == 0.5, (RANK, ALPHA, mods[0].scale)
    assert len(mods) == 92 and sum(p.numel() for p in params) == 2998272, (len(mods), sum(p.numel() for p in params))
    torch.cuda.reset_peak_memory_stats()

    sft_groups = list(groups((by_id[j] for j in schedule), 256))
    n_sft_groups = len(sft_groups)
    assert n_sft_groups == manifest['sft']['groups'], (n_sft_groups, manifest['sft']['groups'])
    mid_step = int(manifest['sft']['mid_step'])
    p75_step = int(manifest['sft']['p75_step'])

    opt_sft = torch.optim.AdamW(params, lr=manifest['sft']['lr_peak'], weight_decay=weight_decay, foreach=False)
    sched_sft = torch.optim.lr_scheduler.LambdaLR(
        opt_sft,
        lr_lambda_factory(n_sft_groups, warmup_steps=manifest['sft']['warmup_steps'], min_ratio=manifest['sft']['cosine_min_ratio']),
    )

    sft_t0 = time.monotonic()
    sft_records = []
    sft_tot_tok = sft_task_tok = sft_rep_tok = 0
    mid_path = W / 'C1-V6.3-SFT-adapter-mid.pt'
    p75_path = W / 'C1-V6.3-SFT-adapter-75.pt'
    mid_sha = p75_sha = None
    for idx, batch in enumerate(sft_groups):
        if idx % 25 == 0:
            check(f'sft:{idx}/{n_sft_groups}')
        cur_lr = opt_sft.param_groups[0]['lr']
        ts = time.monotonic()
        z = group_step(m, mods, opt_sft, batch, 'cuda', chunk=8192, normalization_tokens=256, microbatch_size=16, beta_kl_b0=beta_kl_b0)
        assert abs(z['beta_kl_b0'] - beta_kl_b0) < 1e-12
        assert abs(z['weight_decay'] - weight_decay) < 1e-12
        sched_sft.step()
        torch.cuda.synchronize()
        sec = time.monotonic() - ts
        sft_tot_tok += z['target_tokens']
        sft_task_tok += z['task_tokens']
        sft_rep_tok += z['replay_tokens']
        if idx < 10 or idx % 25 == 0 or idx >= n_sft_groups - 10:
            sft_records.append(dict(z, step=idx, lr=cur_lr, seconds=sec))
        if idx + 1 == mid_step:
            torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, mid_path)
            mid_sha = sha(mid_path)
            write_json('C1-V6.3-SFT-HISTORY.json', {'completed_groups': idx + 1, 'total_groups': n_sft_groups, 'mid_adapter_sha256': mid_sha, 'records': sft_records})
            print(f'[SFT CKPT 50%] saved {mid_path.name} at step {idx+1}/{n_sft_groups} sha={mid_sha[:12]}', flush=True)
        elif idx + 1 == p75_step:
            torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}, p75_path)
            p75_sha = sha(p75_path)
            write_json('C1-V6.3-SFT-HISTORY.json', {'completed_groups': idx + 1, 'total_groups': n_sft_groups, 'mid_adapter_sha256': mid_sha, 'p75_adapter_sha256': p75_sha, 'records': sft_records})
            print(f'[SFT CKPT 75%] saved {p75_path.name} at step {idx+1}/{n_sft_groups} sha={p75_sha[:12]}', flush=True)
        if (idx + 1) % 250 == 0 or idx + 1 == n_sft_groups:
            wall = time.monotonic() - sft_t0
            print(f"[SFT] step {idx+1}/{n_sft_groups} tok={sft_tot_tok} loss={z['loss']:.4f} grad={z['gradient_norm']:.3f} lr={cur_lr:.2e} rate={sft_tot_tok/wall:.1f} tok/s wall={wall:.1f}s", flush=True)

    sft_wall = time.monotonic() - sft_t0
    sft_peaks = {
        'allocated': torch.cuda.max_memory_allocated(),
        'reserved': torch.cuda.max_memory_reserved(),
        'device_free': torch.cuda.mem_get_info()[0],
        'device_total': torch.cuda.mem_get_info()[1],
    }
    sft_state = {n: p.detach().cpu().clone() for n, p in m.named_parameters() if p.requires_grad}
    sft_adapter_path = W / 'C1-V6.3-SFT-adapter.pt'
    torch.save(sft_state, sft_adapter_path)
    sft_adapter_sha = sha(sft_adapter_path)
    sft_summary = {
        'completed_groups': n_sft_groups, 'total_groups': n_sft_groups,
        'target_tokens': sft_tot_tok, 'task_tokens': sft_task_tok, 'replay_tokens': sft_rep_tok,
        'replay_fraction': sft_rep_tok / sft_tot_tok,
        'beta_kl_b0': beta_kl_b0,
        'weight_decay': weight_decay,
        'lr_peak': manifest['sft']['lr_peak'],
        'lr_min': manifest['sft']['lr_min'],
        'warmup_steps': manifest['sft']['warmup_steps'],
        'wall_seconds': sft_wall, 'target_tokens_per_s': sft_tot_tok / sft_wall,
        'adapter_file': sft_adapter_path.name,
        'adapter_sha256': sft_adapter_sha,
        'mid_adapter_file': mid_path.name,
        'mid_adapter_step': mid_step,
        'mid_adapter_sha256': mid_sha,
        'p75_adapter_file': p75_path.name,
        'p75_adapter_step': p75_step,
        'p75_adapter_sha256': p75_sha,
        'peaks': sft_peaks,
    }
    write_json('C1-V6.3-SFT-HISTORY.json', dict(sft_summary, records=sft_records))
    del opt_sft, sched_sft, sft_state
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[STAGE 1 COMPLETE] SFT {sft_tot_tok} tok in {sft_wall:.1f}s ({sft_tot_tok/sft_wall:.1f} tok/s), peak_res={sft_peaks['reserved']/1024**3:.2f} GiB, sha={sft_adapter_sha[:12]}", flush=True)

    # =========================================================================
    # STAGE 1.5: STAGE2-ADMISSION Diagnostic ONLY (NO Stage 2 RLVR / CONT-SFT)
    # =========================================================================
    print('[STAGE 1.5] Running STAGE2-ADMISSION diagnostic on v6.3 pool/dev (1,120 rows; SFT-only, NO Stage 2)...', flush=True)
    adm_t0 = time.monotonic()
    sft_dev_outs = generate_ids_batch(m, dev_id_lists, tok, 'cuda', max_new_tokens=128, batch_size=16,
                                      check_fn=check, stage_label='admission_dev')
    sft_dev_preds = [
        {'id': r['id'], 'family': r['family'], 'response': o['response'],
         'truncated': o['truncated'], 'n_generated': o['n_generated']}
        for r, o in zip(dev_rows, sft_dev_outs)
    ]
    write_jsonl('C1-V6.3-DEV-PREDS-sft.jsonl', sft_dev_preds)

    var_prompts = select_stratified_dev_variance_prompts(dev_rows)
    rollout_groups = []
    for k in range(0, len(var_prompts), 4):
        check(f'admission_var:{k}/64')
        chunk4 = var_prompts[k:k + 4]
        expanded = []
        for r in chunk4:
            expanded.extend([r, r, r, r])
        gens = generate_batch(
            m, expanded, tok, 'cuda', max_new_tokens=128, do_sample=True,
            seed=seed + 10000 + k, temperature=0.7, top_p=0.95, top_k=0,
        )
        for bi, r in enumerate(chunk4):
            g4 = gens[4 * bi:4 * bi + 4]
            rollout_groups.append({
                'id': r['id'],
                'responses': [x[1] for x in g4],
                'truncated': [bool(x[2]) for x in g4],
            })

    gate = stage2_gate(dev_rows, sft_dev_preds, rollout_groups)
    gate['wall_seconds'] = round(time.monotonic() - adm_t0, 2)
    gate['variance_prompt_ids'] = [r['id'] for r in var_prompts]
    gate['variance_sampling'] = {'temperature': 0.7, 'top_p': 0.95, 'top_k': 0}
    gate['stage2_executed'] = False
    write_json('C1-V6.3-STAGE2-ADMISSION.json', gate)
    print(f"[STAGE 1.5 DIAGNOSTIC] admit_rl_learning={gate['admit_rl_learning']} quality={gate['quality_point_gate']} variance={gate['reward_variance_gate']} ({gate['varied_groups']}/{gate['rollout_groups']}) metrics={json.dumps(gate['metrics'])}", flush=True)

    # =========================================================================
    # STAGE 3: Full Exposed Dev Eval on C1-v6.3-SFT
    # =========================================================================
    run_eval_suite('sft', m, full_benchmarks=True, persist_arce=True, reuse_dev_preds=sft_dev_preds)

    train_peaks = {
        'allocated': torch.cuda.max_memory_allocated(),
        'reserved': torch.cuda.max_memory_reserved(),
        'device_free': torch.cuda.mem_get_info()[0],
        'device_total': torch.cuda.mem_get_info()[1],
    }
    del m, params, mods
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 4: Full Unchanged v4 BF16+FP32 export_checks + prose_bf16_kl/nll across mid, 75%, final
    # =========================================================================
    print('[STAGE 4] Running full unchanged v4 BF16+FP32 export_checks + prose BF16 diagnostic across mid, 75%, and final...', flush=True)
    probe_call = next(r for r in train_rows if r['family'] == 'tool:ticket:direct' and r['meta']['action'] == 'call')
    probe_rep_std = next(r for r in train_rows if r['family'] == 'replay:add')
    probe_prose = next(r for r in train_rows if r['family'] == 'replay:if_prose_kw')

    def load_for_parity(adapter_path):
        check('stage4_export_parity')
        me = load_b0_bf16()
        attach(me)
        sd = torch.load(adapter_path, map_location='cuda', weights_only=True)
        with torch.no_grad():
            for n, p in me.named_parameters():
                if n in sd:
                    p.copy_(sd[n])
        return me

    export_payload = c1_v6_3.run_stage4_export_suite(
        [('sft_mid', mid_path), ('sft_75', p75_path), ('sft', sft_adapter_path)],
        load_for_parity,
        [probe_call, probe_rep_std],
        probe_prose,
        'cuda',
        W / 'C1-V6.3-EXPORT-PARITY.json',
    )
    export_peak_reserved = torch.cuda.max_memory_reserved()
    for tag in ('sft_mid', 'sft_75', 'sft'):
        sft_exp = export_payload['results'][tag]
        ep = sft_exp['parity'] or {}
        pdiag = sft_exp['post_convergence_prose_bf16']
        print(
            f"[EXPORT PARITY {tag}] std_8_pass={sft_exp['standard_8_v4_gates_pass']} frob={pdiag['adapter_delta_w_frob']:.4f} "
            f"std_bf16_nll={ep.get('bf16_target_nll_max_abs', float('nan')):.5f} std_bf16_kl={ep.get('bf16_kl_max', float('nan')):.2e} "
            f"prose_bf16_kl={sft_exp['prose_bf16_kl']:.2e} (<=0.005:{sft_exp['prose_bf16_kl_le_0_005']}) "
            f"prose_bf16_nll={sft_exp['prose_bf16_nll']:.5f} (<=0.020:{sft_exp['prose_bf16_nll_le_0_020']}) "
            f"fp32_merge={ep.get('fp32_logit_max_abs', float('nan')):.2e}",
            flush=True,
        )

    final_result = {
        'status': 'C1_V6_3_SFT_COMPLETE',
        'preregistration': 'C1_v6.3_seed1_20261211_lr6e5_warmup40_wd080_betakl012_light_reg_sft',
        'stage2_executed': False,
        'seed': seed,
        'gpu': torch.cuda.get_device_name(0),
        'causal_conv1d_version': cc_ver,
        'sdpa_cuda_mode': 'deterministic_math_sdp',
        'left_pad_prefill_parity': {'kl_max': kl_lp_max, 'max_logit': l_lp_max},
        'sft': sft_summary,
        'stage2_admission_diagnostic': {k: v for k, v in gate.items() if k != 'variance_prompt_ids'},
        'eval_summary': eval_summary,
        'export_parity': export_payload,
        'train_peaks': train_peaks,
        'export_peak_reserved': export_peak_reserved,
        'total_worker_seconds': time.monotonic() - start,
    }
    write_json('C1-V6.3-RESULT.json', final_result)
    check('c1_v6_3_complete')
    print(f"[C1-v6.3 DONE] status={final_result['status']} total_s={final_result['total_worker_seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--authorization', default=str(W / 'C1-V6.3-AUTHORIZATION.json'))
    p.add_argument('--base-b0', default='/workspace/hf-b0')
    a = p.parse_args()
    if a.execute:
        execute(a.base_b0, a.authorization)
    else:
        print(json.dumps(plan(), indent=2))
