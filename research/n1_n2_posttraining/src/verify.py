import collections, hashlib, json, os, resource, socket, subprocess, sys, time
from pathlib import Path

W = Path(__file__).parent
EXPECTED_V5_1_DEV_SHA256 = '3a900a3c18342fc703a150e48d75d2187e6498f4e0db92267a3af2ace0bcd6c2'
EXPECTED_V5_1_VAL_SHA256 = '1a1d52ec138cbe9ede37b0caf997a3ff6c5c6d89851438d1ad3bbddb66e89028'


def _resolve_prior_pool(folder):
    for cand in (
        W.parent / folder / 'completed-cpu/pool',
        W.parent / folder / 'pool',
        W.parent.parent / folder / 'pool',
    ):
        if (cand / 'dev.jsonl').is_file() and (cand / 'val.jsonl').is_file():
            return cand
    raise FileNotFoundError(f'prior pool not found for {folder}')


V5_1_POOL = _resolve_prior_pool('c0-v5.1-20261207')
V6_POOL = _resolve_prior_pool('c0-v6-20261207')
V6_1_POOL = _resolve_prior_pool('c0-v6.1-20261207')
V6_2_POOL = _resolve_prior_pool('c0-v6.2-20261207')

EXPECTED_LEGACY_DEV = {
    'tool:ticket:quoted', 'tool:reminder:quoted', 'tool:sensor:quoted',
    'tool:ticket:dialogue', 'tool:reminder:dialogue', 'tool:sensor:dialogue',
    'replay:reverse', 'replay:code_shift', 'replay:extract',
}
EXPECTED_LEGACY_VAL = {
    'tool:ticket:selection', 'tool:reminder:selection', 'tool:sensor:selection',
    'replay:count_even', 'replay:code_abs', 'replay:grid_path',
}
EXPECTED_NEW_DEV = {
    'tool:ticket:dispatch_pair', 'tool:reminder:dispatch_pair', 'tool:sensor:dispatch_pair',
    'replay:code_max_diff', 'replay:if_prose_upper',
}
EXPECTED_NEW_VAL = {
    'tool:ticket:triage_pair', 'tool:reminder:triage_pair', 'tool:sensor:triage_pair',
    'replay:code_clip_hi', 'replay:if_prose_lines',
}
EXPECTED_NEW_V5_1_TRAIN = {
    'tool:ticket:card_envelope', 'tool:reminder:card_envelope', 'tool:sensor:card_envelope',
    'replay:if_prose_caps',
}
EXPECTED_NEW_V6_TRAIN = {
    'replay:code_assert_sig', 'replay:code_multiline_loop', 'replay:logic_deduction',
}
EXPECTED_NEW_V6_1_TRAIN = {
    'replay:code_string_tuple_dict', 'replay:code_float_formula', 'replay:if_prose_length_end',
}
EXPECTED_NEW_V6_2_TRAIN = {
    'tool:ticket:memo_filter_pick', 'tool:reminder:memo_filter_pick', 'tool:sensor:memo_filter_pick',
    'tool:ticket:panel_pair', 'tool:reminder:panel_pair', 'tool:sensor:panel_pair',
    'replay:if_prose_bullets_freq',
}
FENCED_CODE_OPS = {
    'code_assert_sig', 'code_multiline_loop', 'code_string_tuple_dict', 'code_float_formula',
}
ALL_CODE_OPS = {
    'code_add', 'code_product', 'code_shift', 'code_abs', 'code_count', 'code_scale',
    'code_linear', 'code_piecewise', 'code_max_diff', 'code_clip_hi',
    'code_assert_sig', 'code_multiline_loop', 'code_string_tuple_dict', 'code_float_formula',
}


def read(p):
    return json.loads((W / p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(n, x):
    (W / n).write_text(json.dumps(x, indent=2, allow_nan=False))


def pool_audit():
    from pool import ph, summarize_replay_breakdown
    from verifiers import parse, score_row

    # Verify exact byte-identity of dev.jsonl and val.jsonl against v5.1, v6, v6.1, and v6.2!
    dev_sha = sha(W / 'pool/dev.jsonl')
    val_sha = sha(W / 'pool/val.jsonl')
    assert dev_sha == EXPECTED_V5_1_DEV_SHA256, f'dev.jsonl SHA mismatch: {dev_sha}'
    assert val_sha == EXPECTED_V5_1_VAL_SHA256, f'val.jsonl SHA mismatch: {val_sha}'
    assert dev_sha == sha(V5_1_POOL / 'dev.jsonl') == sha(V6_POOL / 'dev.jsonl') == sha(V6_1_POOL / 'dev.jsonl') == sha(V6_2_POOL / 'dev.jsonl'), 'dev.jsonl differs from v5.1/v6/v6.1/v6.2'
    assert val_sha == sha(V5_1_POOL / 'val.jsonl') == sha(V6_POOL / 'val.jsonl') == sha(V6_1_POOL / 'val.jsonl') == sha(V6_2_POOL / 'val.jsonl'), 'val.jsonl differs from v5.1/v6/v6.1/v6.2'

    rows = {s: [json.loads(l) for l in (W / 'pool' / (s + '.jsonl')).read_text().splitlines()] for s in ('train', 'dev', 'val')}
    seen = {}
    ids = set()
    lengths = {}

    # Independently reconstruct connected components from published edge list.
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        if parent[a] != a:
            parent[a] = find(parent[a])
        return parent[a]

    def union(a, b):
        parent[find(b)] = find(a)

    for a, b in read('pool/GRAPH.json')['edges']:
        union(a, b)

    comp = collections.defaultdict(set)
    split_families = {s: set() for s in ('train', 'dev', 'val')}
    code_ops_seen = set()
    sample_code_rows = {}
    for split, rs in rows.items():
        for r in rs:
            assert r['id'] not in ids
            ids.add(r['id'])
            h = ph(r['prompt'])
            assert h not in seen
            seen[h] = split
            comp[find(r['id'])].add(split)
            split_families[split].add(r['family'])
            assert len(r['target_ids']) == r['active_target_tokens'] and r['target_ids'][-1] == 7
            if r['kind'] == 'tool':
                assert parse(r['target']) == r['meta']['expected']
            if r['kind'] == 'replay' and r['meta']['oracle_operation'] in ALL_CODE_OPS:
                op = r['meta']['oracle_operation']
                assert r['meta'].get('verifier') == 'code', f'expected code verifier for {r["id"]}'
                if op in FENCED_CODE_OPS:
                    assert r['meta']['spec'].get('require_fence') is True, f'require_fence missing for {r["id"]}'
                else:
                    assert not r['meta']['spec'].get('require_fence', False), f'unexpected require_fence for {r["id"]}'
                if op == 'code_float_formula':
                    assert r['meta']['spec'].get('float_tol') == 1e-6, f'float_tol missing for {r["id"]}'
                assert 'assert ' not in r['target'], f'inline assert in code target: {r["id"]}'
                code_ops_seen.add(op)
                sample_code_rows.setdefault(op, r)
            if r['meta'].get('new_v6_2'):
                assert r['source'] == 'project-programmatic-20261210'
            elif r['meta'].get('new_v6_1'):
                assert r['source'] == 'project-programmatic-20261209'
            elif r['meta'].get('new_v6'):
                assert r['source'] == 'project-programmatic-20261208'
            else:
                assert r['source'] == 'project-programmatic-20261207'
            assert score_row(r['target'], r)['exact'] is True, f'gold failed score_row: {r["id"]}'
            lengths[r['id']] = len(r['target_ids'])

    # Verify exact 108 components, 35,200 prompts, all 14 code ops AST-verified, strict dev/val holdout.
    assert code_ops_seen == ALL_CODE_OPS, code_ops_seen
    assert len(ALL_CODE_OPS) == 14
    assert len(comp) == 108, len(comp)
    assert all(len(s) == 1 for s in comp.values())
    assert len(seen) == 35200, len(seen)
    assert len(rows['train']) == 33200 and len(rows['dev']) == 1120 and len(rows['val']) == 880
    assert len(split_families['train']) == 83 and len(split_families['dev']) == 14 and len(split_families['val']) == 11
    assert EXPECTED_NEW_V5_1_TRAIN <= split_families['train']
    assert EXPECTED_NEW_V6_TRAIN <= split_families['train']
    assert EXPECTED_NEW_V6_1_TRAIN <= split_families['train']
    assert EXPECTED_NEW_V6_2_TRAIN <= split_families['train']
    assert split_families['dev'] == (EXPECTED_LEGACY_DEV | EXPECTED_NEW_DEV)
    assert split_families['val'] == (EXPECTED_LEGACY_VAL | EXPECTED_NEW_VAL)
    assert not (split_families['train'] & (EXPECTED_LEGACY_DEV | EXPECTED_LEGACY_VAL | EXPECTED_NEW_DEV | EXPECTED_NEW_VAL))
    assert not ((split_families['dev'] | split_families['val']) & (EXPECTED_NEW_V5_1_TRAIN | EXPECTED_NEW_V6_TRAIN | EXPECTED_NEW_V6_1_TRAIN | EXPECTED_NEW_V6_2_TRAIN))

    # Verify v6.2 Fix #1: train tool:ticket:* "ignore" CALL >= ABST balance.
    ticket_ign_call = sum(
        1 for r in rows['train']
        if r['family'].startswith('tool:ticket:') and 'ignore' in r['prompt'].lower() and r['meta']['action'] == 'call'
    )
    ticket_ign_abst = sum(
        1 for r in rows['train']
        if r['family'].startswith('tool:ticket:') and 'ignore' in r['prompt'].lower() and r['meta']['action'] == 'abstain'
    )
    assert ticket_ign_call >= ticket_ign_abst, (ticket_ign_call, ticket_ign_abst)

    # Verify logic_deduction pool mean active target tokens in [10.0, 18.0] & if_prose_bullets_freq <= 256 tok.
    ld_rows = [r for r in rows['train'] if r['family'] == 'replay:logic_deduction']
    ld_mean = sum(r['active_target_tokens'] for r in ld_rows) / len(ld_rows)
    assert 10.0 <= ld_mean <= 18.0, f'logic_deduction mean tokens out of [10, 18]: {ld_mean:.2f}'
    bf_rows = [r for r in rows['train'] if r['family'] == 'replay:if_prose_bullets_freq']
    bf_max_tok = max(r['active_target_tokens'] for r in bf_rows)
    assert bf_max_tok <= 256, f'if_prose_bullets_freq max tokens exceeds 256: {bf_max_tok}'

    # Verify PEP-8 spaced variants pass score_row (and wrong variants fail) for all 6 legacy code ops.
    for op, make_good, make_bad in [
        ('code_shift', lambda e, b: f'def {e}(x):\n    return x + {b}\n', lambda e, b: f'def {e}(x):\n    return x + {b+1}\n'),
        ('code_add', lambda e, b: f'def {e}(x, y):\n    return x + y\n', lambda e, b: f'def {e}(x, y):\n    return x - y\n'),
        ('code_product', lambda e, b: f'def {e}(x, y):\n    return x * y\n', lambda e, b: f'def {e}(x, y):\n    return x + y\n'),
        ('code_abs', lambda e, b: f'def {e}(x):\n    return x if x >= 0 else -x\n', lambda e, b: f'def {e}(x):\n    return x\n'),
        ('code_scale', lambda e, b: f'def {e}(xs):\n    return [x * {b} for x in xs]\n', lambda e, b: f'def {e}(xs):\n    return [x * {b+1} for x in xs]\n'),
        ('code_count', lambda e, b: f'def {e}(items):\n    return len(items)\n', lambda e, b: f'def {e}(items):\n    return len(items) + 1\n'),
    ]:
        r = sample_code_rows[op]
        e = r['meta']['spec']['entry']
        b = r['meta']['parameters']['b']
        assert score_row(make_good(e, b), r)['exact'] is True, f'PEP-8 variant failed: {op}'
        assert score_row(make_bad(e, b), r)['exact'] is False, f'wrong variant passed: {op}'

    # Verify all 4 fenced code ops reject unfenced and wrong-name outputs.
    for op in sorted(FENCED_CODE_OPS):
        r = sample_code_rows[op]
        e = r['meta']['spec']['entry']
        unfenced = r['target'].replace('```python\n', '').replace('\n```', '')
        assert score_row(unfenced, r)['exact'] is False, f'unfenced should fail: {op}'
        assert score_row(r['target'].replace(f'def {e}', 'def wrong_entry'), r)['exact'] is False, f'wrong_name should fail: {op}'

    # Verify exact original selection wording preserved strictly in val.
    sel_rows = [r for r in rows['val'] if r['family'].endswith(':selection')]
    assert len(sel_rows) == 240 and all(
        r['prompt'].startswith('Ignore record A, which is a note. Record B contains the actual request. A: informational only. B: ')
        for r in sel_rows
    )
    legacy_dev_rows = sum(1 for r in rows['dev'] if r['family'] in EXPECTED_LEGACY_DEV)
    new_dev_rows = sum(1 for r in rows['dev'] if r['family'] in EXPECTED_NEW_DEV)
    legacy_val_rows = sum(1 for r in rows['val'] if r['family'] in EXPECTED_LEGACY_VAL)
    new_val_rows = sum(1 for r in rows['val'] if r['family'] in EXPECTED_NEW_VAL)
    new_v5_1_train_rows = sum(1 for r in rows['train'] if r['meta'].get('new_v5_1'))
    new_v6_train_rows = sum(1 for r in rows['train'] if r['meta'].get('new_v6'))
    new_v6_1_train_rows = sum(1 for r in rows['train'] if r['meta'].get('new_v6_1'))
    new_v6_2_train_rows = sum(1 for r in rows['train'] if r['meta'].get('new_v6_2'))
    new_v6_2_dev_rows = sum(1 for r in rows['dev'] if r['meta'].get('new_v6_2'))
    new_v6_2_val_rows = sum(1 for r in rows['val'] if r['meta'].get('new_v6_2'))
    assert legacy_dev_rows == 720 and new_dev_rows == 400 and legacy_val_rows == 480 and new_val_rows == 400
    assert new_v5_1_train_rows == 1600 and new_v6_train_rows == 1200 and new_v6_1_train_rows == 1200 and new_v6_2_train_rows == 2800
    assert new_v6_2_dev_rows == 0 and new_v6_2_val_rows == 0

    schedule = read('pool/schedule.json')
    counter = collections.Counter(schedule)
    train = {r['id']: r for r in rows['train']}
    assert set(schedule) <= set(train)
    total = sum(lengths[i] * n for i, n in counter.items())
    replay_tok = sum(lengths[i] * n for i, n in counter.items() if train[i]['kind'] == 'replay')
    task_tok = total - replay_tok
    breakdown = summarize_replay_breakdown(schedule, train, total)
    ledger = read('pool/LEDGER.json')
    assert ledger['schema'] == 'nyqo-c0-pool-v6.3'
    assert ledger['schedule_seed'] == 20261211
    assert ledger['excluded_generated_prior_matches'] == 0
    assert total == ledger['exposure_tokens'] and replay_tok == ledger['replay_exposure_tokens'] and task_tok == ledger['task_exposure_tokens']
    # Assert ALL v6.2 token AND row anti-flooding invariants.
    assert task_tok >= 760000 and replay_tok * 3 >= task_tok and replay_tok / total >= .25 and total >= 1000000
    assert breakdown['replay_if_prose_share'] <= 0.050, breakdown
    assert breakdown['replay_code_share'] >= 0.115, breakdown
    assert breakdown['code_fenced_multidomain_share_of_code'] >= 0.55, breakdown
    assert breakdown['max_single_code_op_share_of_code'] <= 0.22, breakdown
    assert breakdown['replay_algo_arith_reasoning_share'] >= 0.090, breakdown
    assert breakdown['max_rows_per_replay_op'] <= 1600, breakdown
    assert breakdown['max_short_algo_op_rows'] <= 850, breakdown
    assert breakdown['tool_row_share'] >= 0.54, breakdown
    assert breakdown['short_2tok_replay_row_share'] <= 0.15, breakdown
    assert breakdown['short_3tok_replay_row_share'] <= 0.15, breakdown

    assert sum(lengths[i] for i in counter) == ledger['actually_used_unique_target_tokens']
    assert sum((n - 1) * lengths[i] for i, n in counter.items()) == ledger['repeated_target_exposures']
    for line in (W / 'pool/SHA256SUMS').read_text().splitlines():
        h, n = line.split('  ', 1)
        assert sha(W / 'pool' / n) == h

    # Test operational Stage2 admission on complete frozen dev IDs (1,120 rows, 14 components).
    from scorers import stage2_gate
    oracle = [{'id': r['id'], 'family': r['family'], 'response': r['target'], 'truncated': False} for r in rows['dev']]
    groups = [{'id': r['id'], 'responses': [r['target'], '{}', '{}', '{}'], 'truncated': [False] * 4} for r in rows['dev'][:32]]
    assert not stage2_gate(rows['dev'], oracle)['admit_rl_learning'], 'no rollout variance receipt must block'
    gate = stage2_gate(rows['dev'], oracle, groups)
    assert gate['admit_rl_learning']
    bad = [dict(p, response='{}') for p in oracle]
    assert not stage2_gate(rows['dev'], bad, groups)['admit_rl_learning']
    abst = [dict(p, response='{"action":"abstain","tool":null,"arguments":{}}') for p in oracle]
    assert not stage2_gate(rows['dev'], abst, groups)['admit_rl_learning']

    write('POOL-VERIFIED.json', {
        'schema': 'nyqo-c0-pool-v6.3',
        'graph_components_reconstructed': len(comp),
        'splits_disjoint': True,
        'dev_jsonl_sha256': dev_sha,
        'val_jsonl_sha256': val_sha,
        'dev_val_byte_identical_to_v5_1_v6_v6_1_and_v6_2': True,
        'legacy_v4_dev_val_strictly_held_out': True,
        'legacy_v4_dev_rows': legacy_dev_rows,
        'new_v5_dev_rows': new_dev_rows,
        'new_v6_2_dev_rows': new_v6_2_dev_rows,
        'legacy_v4_val_rows': legacy_val_rows,
        'new_v5_val_rows': new_val_rows,
        'new_v6_2_val_rows': new_v6_2_val_rows,
        'new_v5_1_train_rows': new_v5_1_train_rows,
        'new_v6_train_rows': new_v6_train_rows,
        'new_v6_1_train_rows': new_v6_1_train_rows,
        'new_v6_2_train_rows': new_v6_2_train_rows,
        'ticket_train_ignore_call_rows': ticket_ign_call,
        'ticket_train_ignore_abstain_rows': ticket_ign_abst,
        'zero_inline_assert_in_code_targets': True,
        'logic_deduction_pool_mean_target_tokens': ld_mean,
        'if_prose_bullets_freq_max_target_tokens': bf_max_tok,
        'all_14_code_ops_use_ast_verifier': True,
        'fenced_v6_2_code_ops_require_fence_verified': True,
        'legacy_code_pep8_variants_verified': True,
        'unique_prompts': len(seen),
        'all_gold_verified_by_score_row': True,
        'exposure_tokens_reconstructed': total,
        'task_exposure_tokens': task_tok,
        'replay_exposure_tokens': replay_tok,
        'replay_share': replay_tok / total,
        'replay_token_breakdown': breakdown,
        'stage2_gate_oracle_pass_invalid_and_always_abstain_fail': True,
        'oracle_gate': gate,
        'candidate_learning_admission': 'NOT_MEASURED; no full SFT training',
        'pool_manifest_sha256': sha(W / 'pool/SHA256SUMS'),
    })
    return rows


def prepare():
    import zipfile
    from pool import resolve_b0_path
    for p in read('AUX-PINS.json'):
        assert sha(W / p['path']) == p['sha256']
    for p in (W / 'nltk_data/tokenizers').glob('*.zip'):
        with zipfile.ZipFile(p) as z:
            assert all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in z.namelist())
            z.extractall(p.parent)
    os.environ['NLTK_DATA'] = str(W / 'nltk_data')
    for p in read('SOURCE-PINS.json'):
        assert sha(W / p['path']) == p['sha256']
    r = subprocess.run([sys.executable, '-m', 'unittest', '-v', 'test_trainer', 'test_control'], cwd=W)
    assert r.returncode == 0
    rows = pool_audit()
    tr = rows['train']
    chosen = []
    # Cover new v6.2 ops (memo_filter_pick, panel_pair, if_prose_bullets_freq) alongside
    # v6/v6.1 ops interleaved so 2-step SFT (budget=128) gets both task & replay.
    for kind_spec, op in [
        (('ticket', 'memo_filter_pick', 'call'), 'code_string_tuple_dict'),
        (('ticket', 'panel_pair', 'call'), 'logic_deduction'),
        (('reminder', 'memo_filter_pick', 'call'), 'code_float_formula'),
        (('ticket', 'panel_pair', 'abstain'), 'if_prose_bullets_freq'),
        (('sensor', 'panel_pair', 'call'), 'code_assert_sig'),
        (('sensor', 'memo_filter_pick', 'abstain'), 'code_multiline_loop'),
    ]:
        k, fmt, act = kind_spec
        chosen.append(next(r['id'] for r in tr if r['family'] == f'tool:{k}:{fmt}' and r['meta']['action'] == act))
        chosen.append(next(r['id'] for r in tr if r['kind'] == 'replay' and r['meta']['oracle_operation'] == op))
    write('CPU-SCHEDULE.json', chosen * 2)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_b0_path(), local_files_only=True)
    from scorers import fixture_checks
    write('OFFICIAL-INTERFACES.json', fixture_checks(tok))

    files = [
        p for p in W.rglob('*')
        if p.is_file()
        and (p.suffix in ('.py', '.md', '.txt', '.sh') or p.name in ('SOURCE-PINS.json', 'LEGACY-PINS.json'))
        and 'private-venv' not in p.parts
        and 'pool-initial' not in p.parts
        and 'nltk_data' not in p.parts
        and '__pycache__' not in p.parts
        and not p.name.startswith('pool-initial')
    ]
    pins = {str(p.relative_to(W)): sha(p) for p in files}
    pins['AUX-PINS.json'] = sha(W / 'AUX-PINS.json')
    pins['runs/G0-20261029/download_receipt.json'] = sha(W / 'runs/G0-20261029/download_receipt.json')
    pins['pool/SHA256SUMS'] = sha(W / 'pool/SHA256SUMS')
    pins['CPU-SCHEDULE.json'] = sha(W / 'CPU-SCHEDULE.json')
    assert 'c1_v6_3.py' in pins and 'PREREGISTRATION-v6.3.md' in pins
    write('FROZEN.json', pins)

    from c0 import plan
    write('C0-DRY-PLAN.json', plan())
    r_ctrl = subprocess.run([sys.executable, 'c0_control.py'], cwd=W, capture_output=True, text=True, check=True)
    write('C0-CONTROLLER-DRY.json', json.loads(r_ctrl.stdout))
    r_c1 = subprocess.run([sys.executable, 'c1_v6_3.py', '--dry-plan'], cwd=W, capture_output=True, text=True, check=True)
    write('C1-V6.3-DRY-PLAN.json', json.loads(r_c1.stdout))
    write('PREPARED.json', {
        'host': socket.gethostname(),
        'preregistration': 'v6.3_rank8_alpha4_lr6e5_wd080_betakl012_light_reg_sft',
        'freeze_sha256': sha(W / 'FROZEN.json'),
        'pool_manifest_sha256': sha(W / 'pool/SHA256SUMS'),
        'paid_authorization_present': (W / 'C0-AUTHORIZATION.json').exists(),
        'gpu_hold': True,
        'next': 'CPU model smoke then artifact audit; $0 GPU hold active',
    })


def smoke():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from pool import resolve_b0_path
    from trainer import (
        RANK, ALPHA, DEFAULT_SFT_LR, DEFAULT_BETA_KL_B0, DEFAULT_SFT_WEIGHT_DECAY,
        MixedLoRA, attach, train, export_checks, rl_group_step, generate_batch,
        hidden, hidden_batch, _trim_mem,
    )
    from c0 import verify_bundle

    verify_bundle()
    n_threads = max(1, int(os.environ.get('NYQO_CPU_THREADS', '2')))
    torch.set_num_threads(n_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261211)
    torch.use_deterministic_algorithms(True)
    base = resolve_b0_path()
    for p in read('LEGACY-PINS.json')['model_files']:
        if p.get('tag') == 'b0':
            assert sha(Path(base) / Path(p['path']).name) == p['expected']

    schedule = read('CPU-SCHEDULE.json')
    need_ids = set(schedule)
    rows = []
    memo_call = panel_abstain = direct_call = add_replay = if_prose_kw_probe = code_string_row = code_float_row = None
    with (W / 'pool/train.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r['id'] in need_ids:
                rows.append(r)
            if memo_call is None and r['family'] == 'tool:ticket:memo_filter_pick' and r['meta']['action'] == 'call':
                memo_call = r
            if panel_abstain is None and r['family'] == 'tool:ticket:panel_pair' and r['meta']['action'] == 'abstain':
                panel_abstain = r
            if direct_call is None and r['family'] == 'tool:ticket:direct' and r['meta']['action'] == 'call':
                direct_call = r
            if add_replay is None and r['family'] == 'replay:add':
                add_replay = r
            if if_prose_kw_probe is None and r['family'] == 'replay:if_prose_kw':
                if_prose_kw_probe = r
            if code_string_row is None and r['family'] == 'replay:code_string_tuple_dict':
                code_string_row = r
            if code_float_row is None and r['family'] == 'replay:code_float_formula':
                code_float_row = r
    assert all(x is not None for x in (memo_call, panel_abstain, direct_call, add_replay, if_prose_kw_probe, code_string_row, code_float_row))
    assert len(rows) == len(need_ids)

    start = time.monotonic()
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, attn_implementation='sdpa').eval()
    params, mods = attach(m)
    assert RANK == 8 and ALPHA == 4 and DEFAULT_SFT_LR == 6e-5 and DEFAULT_BETA_KL_B0 == 0.12 and DEFAULT_SFT_WEIGHT_DECAY == 0.80
    assert mods[0].scale == 0.5 and len(mods) == 92 and sum(p.numel() for p in params) == 2998272
    lora_scale = mods[0].scale
    init = [p.detach().clone() for p in params]

    # 2-group batched SFT with fixed normalization=128 and v6.3 lr=6e-5, wd=0.80, beta_kl_b0=0.12.
    print(f'[smoke] starting 2-group SFT on CPU ({n_threads} threads)...', flush=True)
    records = train(
        m, mods, rows, schedule, W / 'CPU-UPDATES.json',
        token_budget=128, max_groups=2, lr=6e-5, microbatch_size=4, chunk=8192,
        beta_kl_b0=0.12, weight_decay=0.80,
    )
    print(f'[smoke] SFT done in {time.monotonic() - start:.1f}s', flush=True)
    delta = sum(float((p.detach() - x).square().sum()) for p, x in zip(params, init))
    assert delta > 0
    del init
    assert all(
        r['normalization_tokens'] == 128 and r['per_token_objective_coefficient'] == 1 / 128
        and r['beta_kl_b0'] == 0.12 and r['weight_decay'] == 0.80
        for r in records
    )
    replay_tokens = sum(r['replay_tokens'] for r in records)
    task_tokens = sum(r['task_tokens'] for r in records)
    assert replay_tokens > 0 and task_tokens > 0
    assert abs(sum(r['replay_objective_coefficient_sum'] for r in records) - replay_tokens / 128) < 1e-12
    assert abs(sum(r['task_objective_coefficient_sum'] for r in records) - task_tokens / 128) < 1e-12

    sft_state = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    torch.save(sft_state, W / 'CPU-SFT-adapter.pt')
    for p in params:
        p.grad = None
    _trim_mem()

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0, foreach=False)
    rl = []
    rl_batches = [[memo_call, code_string_row], [panel_abstain, code_float_row]]
    rl_batch_ids = [[r['id'] for r in b] for b in rl_batches]
    for i, rl_batch in enumerate(rl_batches):
        z = rl_group_step(
            m, params, mods, opt, sft_state, rl_batch, tok, 'cpu',
            max_new_tokens=32, seed=20261211 + i * 2, chunk=8192,
            check_causal=True, beta_sft=0.10, beta_b0=0.04, center_advantage=True,
            temperature=0.7, top_p=0.95, top_k=0,
        )
        assert z['parameter_delta_squared'] > 0
        assert z['beta_sft'] == 0.10 and z['beta_b0'] == 0.04 and z['temperature'] == 0.7 and z['top_p'] == 0.95
        assert 'weighted_kl_sft' in z and 'weighted_kl_b0' in z and 'pg_active' in z and 'advantages' in z and 'exact_count' in z
        rl.append(z)
        write('CPU-RL.json', rl)

    print(f'[smoke] RL done in {time.monotonic() - start:.1f}s; running greedy + export parity...', flush=True)
    # Left-padded batched greedy B=2 vs B=1 parity check on distinct-length real prompts.
    g_pair = [direct_call, add_replay]
    gb = generate_batch(m, g_pair, tok, 'cpu', max_new_tokens=16, do_sample=False)
    gs = [generate_batch(m, [r], tok, 'cpu', max_new_tokens=16, do_sample=False)[0] for r in g_pair]
    greedy_matches = sum(a == b for a, b in zip(gb, gs))

    torch.save({n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}, W / 'CPU-adapter.pt')
    state = torch.load(W / 'CPU-adapter.pt', weights_only=True)
    assert sum(p.numel() for p in state.values()) == 2998272 and all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in state.values())

    # Free training-only structures before BF16+FP32 parity checks.
    for p in params:
        p.grad = None
    del rows, sft_state, opt, state, tok, gb, gs, memo_call, panel_abstain, code_string_row, code_float_row, rl_batches
    _trim_mem()

    # 1) BF16 distributional & right-padded batch parity diagnostic on high-entropy prose probe (if_prose_kw:0).
    with torch.no_grad():
        hb, _, spans = hidden_batch(m, [direct_call, if_prose_kw_probe], 'cpu')
        off, t = spans[1]
        hs = hidden(m, if_prose_kw_probe, 'cpu')
        ppos = sorted(set([0, t - 1]))
        head = m.get_output_embeddings()
        va = head(hb[off:off + t][ppos])
        vb = head(hs[ppos])
        lpa = va.log_softmax(-1)
        lpb = vb.log_softmax(-1)
        prose_batch_logit = float((va - vb).abs().max())
        prose_batch_kl = float((lpa.exp() * (lpa - lpb)).sum(-1).abs().max())
        assert prose_batch_logit <= 1.0 and prose_batch_kl <= 0.015, (prose_batch_logit, prose_batch_kl)
        wrappers = []
        for n, q in list(m.named_modules()):
            if isinstance(q, MixedLoRA):
                a, b = n.rsplit('.', 1)
                wrappers.append((m.get_submodule(a), b, q))
        originals = [q.base.weight.detach().clone() for _, _, q in wrappers]
        py = torch.tensor([if_prose_kw_probe['target_ids'][k] for k in ppos])
        nll0 = -lpb[torch.arange(len(ppos)), py]
        live_target_token_nll = [float(x) for x in nll0]
        live_target_token_prob = [float((-x).exp()) for x in nll0]
        for p_mod, l_name, q in wrappers:
            q.base.weight.copy_((q.base.weight.float() + q.scale * (q.B @ q.A)).to(q.base.weight.dtype))
            setattr(p_mod, l_name, q.base)
        hs_merged = hidden(m, if_prose_kw_probe, 'cpu')
        vm = head(hs_merged[ppos])
        lpm = vm.log_softmax(-1)
        nll1 = -lpm[torch.arange(len(ppos)), py]
        prose_logit = float((vb - vm).abs().max())
        prose_nll = float((nll0 - nll1).abs().max())
        prose_kl = float((lpb.exp() * (lpb - lpm)).sum(-1).abs().max())
        assert prose_logit <= 1.0 and prose_kl <= 0.005, (prose_logit, prose_kl, prose_nll)
        for (p_mod, l_name, q), v_orig in zip(wrappers, originals):
            q.base.weight.copy_(v_orig)
            setattr(p_mod, l_name, q)
    del originals, wrappers, hb, hs, hs_merged, head, va, vb, vm, lpa, lpb, lpm, py, nll0, nll1
    _trim_mem()
    prose_bf16_diagnostic = {
        'probe_id': if_prose_kw_probe['id'],
        'batched_with_probe_id': direct_call['id'],
        'positions': ppos,
        'bf16_batch_logit_max_abs': prose_batch_logit,
        'bf16_batch_kl_max': prose_batch_kl,
        'bf16_logit_max_abs': prose_logit,
        'bf16_kl_max': prose_kl,
        'bf16_target_nll_max_abs': prose_nll,
        'live_target_token_nll': live_target_token_nll,
        'live_target_token_prob': live_target_token_prob,
        'thresholds_enforced': {'bf16_batch_logit_max_abs': 1.0, 'bf16_batch_kl_max': 0.015, 'bf16_logit_max_abs': 1.0, 'bf16_kl_max': 0.005},
        'explanation': 'Unconverged 2-step CPU smoke leaves target prose token probability deep in the softmax tail (p(y) << 1); BF16 distributional KL (<=0.005), BF16 logit (<=1.0), and exact FP32 batch/trunc/merge (<=1e-4 / <=1e-3 / <=1e-4) all pass with zero threshold relaxation in export_checks. Post-convergence prose BF16 parity is measured non-abortingly on every trained adapter in Stage 4 of C1-v6.3.',
    }

    # 2) Run unchanged export_checks (all 8 v4 BF16+FP32 gates on [direct_call, add_replay])
    # plus strict FP32 batch/trunc/merge gates across ALL 3 probes including if_prose_kw:0.
    export_probes = [direct_call, add_replay]
    export_probe_ids = [r['id'] for r in export_probes]
    fp32_export_probe_ids = [r['id'] for r in export_probes + [if_prose_kw_probe]]
    parity = export_checks(m, export_probes, 'cpu', check_bf16=True, extra_fp32_rows=[if_prose_kw_probe])
    verify_bundle()
    write('CPU-SMOKE.json', dict(
        preregistration='v6.3_rank8_alpha4_lr6e5_wd080_betakl012_light_reg_sft',
        lora_rank=RANK,
        lora_alpha=ALPHA,
        lora_scale=lora_scale,
        sft_lr_peak=6e-5,
        sft_lr_min=6e-6,
        sft_warmup_steps=40,
        sft_weight_decay=0.80,
        beta_kl_b0=0.12,
        beta_sft=0.10,
        beta_b0=0.04,
        rl_temperature=0.7,
        rl_top_p=0.95,
        rl_top_k=0,
        target_linear_modules=len(mods),
        trainable_fp32_params=2998272,
        updates=len(records),
        target_tokens=task_tokens + replay_tokens,
        replay_tokens=replay_tokens,
        task_tokens=task_tokens,
        normalization_tokens_per_step=128,
        microbatch_size=4,
        vocab_stream_chunk=8192,
        parameter_delta_squared=delta,
        rl_steps=len(rl),
        rl_batch_ids=rl_batch_ids,
        rl_deltas=[x['parameter_delta_squared'] for x in rl],
        rl_weighted_kl_sft=[x['weighted_kl_sft'] for x in rl],
        rl_weighted_kl_b0=[x['weighted_kl_b0'] for x in rl],
        rl_pg_active=[x['pg_active'] for x in rl],
        rl_exact_counts=[x['exact_count'] for x in rl],
        greedy_left_pad_batch2_vs_single_matches=f'{greedy_matches}/2',
        export_probe_ids=export_probe_ids,
        fp32_export_probe_ids=fp32_export_probe_ids,
        parity=parity,
        prose_bf16_diagnostic=prose_bf16_diagnostic,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        seconds=time.monotonic() - start,
        sft_adapter_sha256=sha(W / 'CPU-SFT-adapter.pt'),
        adapter_sha256=sha(W / 'CPU-adapter.pt'),
        scope='v6.3 rank=8 alpha=4 (scale=0.5) lr=6e-5->6e-6 warmup=40 wd=0.80 beta_kl_b0=0.12 rebalanced dual-KL GRPO (beta_sft=0.10, beta_b0=0.04, T=0.7, top_p=0.95) BF16 CPU paths/FP32 streaming, prefix, batch and merge (unchanged v4 BF16+FP32 gates on [direct_call, add_replay]; BF16 KL/logit/batch + strict FP32 batch/trunc/merge gates on if_prose_kw:0) only; CUDA/VRAM not measured; $0 GPU hold; no efficacy claim',
    ))


if __name__ == '__main__':
    {'prepare': prepare, 'smoke': smoke}[sys.argv[1]]()
