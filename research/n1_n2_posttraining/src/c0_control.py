"""Dry-only control-host spend/deadline/teardown guard for PREREGISTRATION-v6.3.
STRICT $0 GPU HOLD: paid_execution_enabled is False, provider_calls is 0.
NEVER rents or invokes provider CLIs. CPU tests use FakeProvider only.
"""
import argparse, json, math, re
from pathlib import Path

TOTAL_BUDGET_ENVELOPE_USD = 15.00
PRIOR_SPENT_USD = 3.456
REMAINING_BUDGET_USD = 11.544
VAST_CREDIT_FLOOR_USD = 8.00
PHASE_CAPS_USD = {
    'C1-v6.3': 0.60,
    'C2-v6.3': 1.50,
}
OWNED_LABEL_PREFIX = 'nyqo-v6.3-'


class Stop(RuntimeError):
    pass


def guard_reason(a, live, elapsed, spent_upper, heartbeat_age=0, worker_done=False, worker_failed=False):
    if worker_failed:
        return 'worker_failed'
    if worker_done:
        return 'complete'
    if not isinstance(live, dict) or live.get('label') != a['label'] or live.get('id') != a['instance_id']:
        return 'identity'
    price = live.get('dph_total')
    if type(price) not in (float, int) or not math.isfinite(price) or price < 0 or price > 0.6:
        return 'price'
    deadline = a.get('deadline_s', 2400)
    if elapsed >= deadline:
        return 'deadline_reserve'
    default_cap = PHASE_CAPS_USD.get(a.get('phase'), 0.60)
    spend_limit = a.get('stop_spend_upper_usd', default_cap)
    if not math.isfinite(spent_upper) or spent_upper >= spend_limit:
        return 'spend_reserve'
    if heartbeat_age > 45:
        return 'worker_heartbeat'
    return None


def worker_age(a, hb, now):
    if not isinstance(hb, dict) or hb.get('nonce') != a.get('guard_nonce') or hb.get('instance_id') != a['instance_id']:
        return float('inf')
    age = now - hb.get('utc_epoch', float('-inf'))
    return age if math.isfinite(age) and age >= 0 else float('inf')


def teardown(provider, a, attempts=3):
    for _ in range(attempts):
        try:
            live = provider.get(a['instance_id'])
        except Exception:
            continue
        if live is None:
            return {'verified_absent': True, 'instance_id': a['instance_id']}
        if live.get('label') != a['label']:
            return {'verified_absent': False, 'refused': 'identity_changed'}
        try:
            provider.destroy(a['instance_id'])
        except Exception:
            pass
    try:
        absent = provider.get(a['instance_id']) is None
    except Exception:
        absent = False
    return {'verified_absent': absent, 'instance_id': a['instance_id']}


def endpoint(a):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]+', a['ssh_host']) or not 1 <= a['ssh_port'] <= 65535:
        raise ValueError('endpoint')
    for k in ('remote_workdir', 'remote_python', 'base_path'):
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+', a[k]) or '..' in Path(a[k]).parts:
            raise ValueError('remote path')
    return [
        'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
        '-o', 'ConnectTimeout=10', '-p', str(a['ssh_port']), a['ssh_host'],
    ]


def dry_status():
    return {
        'mode': 'DRY_ONLY',
        'paid_execution_enabled': False,
        'gpu_hold': True,
        'provider_calls': 0,
        'rent_capability': False,
        'approval_required': True,
        'deadline_s': 2400,
        'poll_interval_s': 15,
        'total_budget_envelope_usd': TOTAL_BUDGET_ENVELOPE_USD,
        'prior_spent_usd': PRIOR_SPENT_USD,
        'remaining_budget_usd': REMAINING_BUDGET_USD,
        'vast_credit_floor_usd': VAST_CREDIT_FLOOR_USD,
        'phase_caps_usd': dict(PHASE_CAPS_USD),
        'owned_label_prefix': OWNED_LABEL_PREFIX,
        'artifact_compression': 'gzip',
        'artifact_timeout_s': 240,
        'teardown_verifies_owned_absence': True,
    }


def execute(auth=None, output=None):
    raise RuntimeError('v6.3 controller is DRY_ONLY ($0 GPU hold; provider_calls=0)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--authorization', default='C0-AUTHORIZATION.json')
    p.add_argument('--output', default='c0-controller-output')
    a = p.parse_args()
    if a.execute:
        execute(a.authorization, a.output)
    else:
        print(json.dumps(dry_status()))
