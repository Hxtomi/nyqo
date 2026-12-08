"""Prospective v6.3 dry-only calibration/training plan & approval contract.
STRICT $0 GPU HOLD: paid_execution_enabled is False; never rents or touches GPUs.
Budget envelope: $3.456 prior spent ($0.323 C0 + $0.994 C1-v4 + $0.445 C1-v5 + $0.560 C1-v5.1 + $0.400 C1-v6A + $0.388 C1-v6.1 + $0.346 C1-v6.2) /
$11.544 remaining of $15.00; Vast credit floor $8.00 + phase cap required (>= $8.60 for C1-v6.3);
prospective caps C1-v6.3 <= $0.60, C2-v6.3 <= $1.50.
"""
import argparse, hashlib, json, math, time
from pathlib import Path

W = Path(__file__).parent
TOTAL_BUDGET_ENVELOPE_USD = 15.00
PRIOR_SPENT_USD = 3.456
REMAINING_BUDGET_USD = 11.544
VAST_CREDIT_FLOOR_USD = 8.00
PHASE_CAPS_USD = {
    'C1-v6.3': 0.60,
    'C2-v6.3': 1.50,
}
OWNED_LABEL_PREFIX = 'nyqo-v6.3-'


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(n):
    return json.loads((W / n).read_text())


def write(n, x):
    (W / n).write_text(json.dumps(x, indent=2, allow_nan=False))


def verify_bundle():
    for n, h in read('FROZEN.json').items():
        if sha(W / n) != h:
            raise ValueError('bundle changed: ' + n)
    for line in (W / 'pool/SHA256SUMS').read_text().splitlines():
        h, n = line.split('  ', 1)
        if Path(n).name != n or sha(W / 'pool' / n) != h:
            raise ValueError('pool changed')


def plan():
    verify_bundle()
    return {
        'scope': 'PREREGISTRATION-v6.3 CPU-verified dry plan only ($0 GPU hold); C2-v6.3 unauthorized',
        'preregistration': 'v6.3_rank8_alpha4_lr6e5_wd080_betakl012_light_reg_sft',
        'approval_present': (W / 'C0-AUTHORIZATION.json').exists(),
        'freeze_sha256': sha(W / 'FROZEN.json'),
        'pool_manifest_sha256': sha(W / 'pool/SHA256SUMS'),
        'lora_rank': 8,
        'lora_alpha': 4,
        'lora_scale': 0.5,
        'sft_lr_peak': 6e-5,
        'sft_lr_min': 6e-6,
        'sft_warmup_steps': 40,
        'sft_weight_decay': 0.80,
        'beta_kl_b0': 0.12,
        'target_linear_modules': 92,
        'trainable_fp32_params': 2998272,
        'merged_extra_serving_params': 0,
        'rl_algorithm': 'centered_advantage_rebalanced_dual_kl_grpo',
        'beta_sft': 0.10,
        'beta_b0': 0.04,
        'rl_temperature': 0.7,
        'rl_top_p': 0.95,
        'rl_top_k': 0,
        'false_abstain_reward': -1.5,
        'center_advantage': True,
        'arce_per_item_preds_pattern': 'C1-V6.3-ARCE-PREDS-{tag}.jsonl',
        'stage4_finish_all_adapters': True,
        'gpu': 'RTX4090-class24GB',
        'reserved_vram_cap_bytes': 18 * 1024 ** 3,
        'sft_microbatch_size': 16,
        'vocab_stream_chunk': 8192,
        'max_new_tokens': 128,
        'rl_probe_max_new_tokens': 256,
        'unit_wall_seconds': 3000,
        'work_stop_seconds': 2400,
        'total_budget_envelope_usd': TOTAL_BUDGET_ENVELOPE_USD,
        'prior_spent_usd': PRIOR_SPENT_USD,
        'remaining_budget_usd': REMAINING_BUDGET_USD,
        'vast_credit_floor_usd': VAST_CREDIT_FLOOR_USD,
        'phase_caps_usd': dict(PHASE_CAPS_USD),
        'owned_label_prefix': OWNED_LABEL_PREFIX,
        'compute_price_ceiling': 0.6,
        'sdpa_cuda_mode': 'deterministic_math_sdp',
        'parity': {
            'same_len_future_mut_max_logits': 0.0,
            'BF16_vs_dense_stream_loss_abs': 0.002,
            'BF16_b1_trunc_kl_max': 0.005,
            'BF16_batch_kl_max': 0.015,
            'BF16_merge_kl_max': 0.005,
            'BF16_merge_target_nll_max_abs': 0.02,
            'BF16_logit_max_abs': 1.0,
            'FP32_batch_max_abs': 1e-4,
            'FP32_trunc_prefix_max_abs': 1e-3,
            'FP32_merge_max_abs': 1e-4,
        },
        'paid_execution_enabled': False,
        'gpu_hold': True,
        'provider_calls': 0,
    }


def approval(path):
    a = json.loads(Path(path).read_text())
    phase = a.get('phase')
    if a.get('approved_by') != 'Daniel' or phase not in PHASE_CAPS_USD or not a.get('approval_message_id'):
        raise ValueError('explicit v6.3 phase approval required')
    if type(a.get('expires_at')) not in (int, float) or not math.isfinite(a['expires_at']) or not time.time() < a['expires_at']:
        raise ValueError('approval expired/missing expiry')
    if a.get('freeze_sha256') != sha(W / 'FROZEN.json') or a.get('pool_manifest_sha256') != sha(W / 'pool/SHA256SUMS'):
        raise ValueError('approval scope changed')
    if type(a.get('instance_id')) is not int or a['instance_id'] <= 0 or not a.get('label', '').startswith(OWNED_LABEL_PREFIX):
        raise ValueError('owned instance binding absent')
    prior = a.get('prior_spent_usd', PRIOR_SPENT_USD)
    cap = a.get('budget_usd', float('inf'))
    hourly = a.get('hourly_usd', float('inf'))
    phase_cap = PHASE_CAPS_USD[phase]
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
        raise ValueError('vast credit floor + cap headroom not met')
    return a


def execute(base=None, auth=None):
    raise RuntimeError('v6.3 paid execution is disabled ($0 GPU hold; dry-only bundle)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--authorization', default=str(W / 'C0-AUTHORIZATION.json'))
    p.add_argument('--base')
    a = p.parse_args()
    if a.execute:
        execute(a.base, a.authorization)
    else:
        print(json.dumps(plan(), indent=2))
