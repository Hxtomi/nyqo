"""Independent control-host spend/deadline/teardown guard for C1-v6.3 Seed 1 (20261211).
NEVER rents. Launches remote worker fully detached via Python Popen(start_new_session=True,
close_fds=True) so OpenSSH returns in <1s and worker is immune to SSH SIGPIPE.
Enforces $0.50 early spend reserve / $0.60 hard cap / 3600 s wall reserve, mirrors
compressed artifacts.tar.gz (incl. C1-V6.3-SFT-adapter.pt, C1-V6.3-SFT-adapter-mid.pt,
C1-V6.3-SFT-adapter-75.pt, C1-V6.3-ARCE-PREDS-*.jsonl, C1-V6.3-EXPORT-PARITY.json,
C1-V6.3-MBPP-GEN-sft.jsonl), and destroys ONLY the owned nyqo-v6.3-* contract ID.
"""
import argparse
import json
import math
import re
import shlex
import subprocess
import time
from pathlib import Path

W = Path(__file__).parent
HARD_CAP_USD = 0.60
EARLY_SPEND_RESERVE_USD = 0.50
WALL_RESERVE_SECONDS = 3600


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
    if type(price) not in (float, int) or not math.isfinite(price) or price < 0 or price > 0.60:
        return 'price'
    if elapsed >= WALL_RESERVE_SECONDS:
        return 'deadline_reserve'
    if not math.isfinite(spent_upper) or spent_upper >= EARLY_SPEND_RESERVE_USD:
        return 'spend_reserve'
    if heartbeat_age > 300:
        return 'worker_heartbeat'
    return None


def worker_age(a, hb, now):
    if not isinstance(hb, dict) or hb.get('nonce') != a.get('guard_nonce') or hb.get('instance_id') != a['instance_id']:
        return float('inf')
    age = now - hb.get('utc_epoch', float('-inf'))
    return age if math.isfinite(age) and age >= 0 else float('inf')


class Provider:
    def cli(self, *args):
        last = None
        for attempt in range(4):
            try:
                r = subprocess.run(['vastai', *map(str, args), '--raw'], capture_output=True, text=True, timeout=45)
                text = r.stdout or ''
                err = r.stderr or ''
                if r.returncode == 0:
                    positions = [i for i in (text.find('['), text.find('{')) if i >= 0]
                    if positions:
                        return json.loads(text[min(positions):])
                last = f'rc={r.returncode} err={err[:160]} out={text[:160]}'
            except subprocess.TimeoutExpired:
                last = 'timeout_45s'
            time.sleep(15 * (2 ** attempt))
        raise RuntimeError('provider cli failed: ' + str(last))

    def instances(self):
        x = self.cli('show', 'instances')
        return x if isinstance(x, list) else x['instances']

    def get(self, i):
        return next((x for x in self.instances() if int(x['id']) == i), None)

    def destroy(self, i):
        self.cli('destroy', 'instance', i, '-y')


def teardown(provider, a, attempts=4):
    for _ in range(attempts):
        try:
            live = provider.get(a['instance_id'])
        except Exception:
            time.sleep(5)
            continue
        if live is None:
            return {'verified_absent': True, 'instance_id': a['instance_id']}
        if live.get('label') != a['label']:
            return {'verified_absent': False, 'refused': 'identity_changed'}
        try:
            provider.destroy(a['instance_id'])
        except Exception:
            pass
        time.sleep(5)
    try:
        absent = provider.get(a['instance_id']) is None
    except Exception:
        absent = False
    return {'verified_absent': absent, 'instance_id': a['instance_id']}


def endpoint(a):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]+', a['ssh_host']) or not 1 <= a['ssh_port'] <= 65535:
        raise ValueError('endpoint')
    for k in ('remote_workdir', 'remote_python', 'base_b0'):
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+', a[k]) or '..' in Path(a[k]).parts:
            raise ValueError('remote path: ' + k)
    return [
        'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
        '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=6',
        '-p', str(a['ssh_port']), a['ssh_host'],
    ]


def build_tar_cmd(remote_workdir):
    tar_sh = (
        f"cd {shlex.quote(remote_workdir)} && shopt -s nullglob && "
        "cand=(C1-V6.3-RESULT.json C1-V6.3-EVAL-SUMMARY.json C1-V6.3-STAGE2-ADMISSION.json C1-V6.3-EXPORT-PARITY.json "
        "C1-V6.3-SFT-HISTORY.json C1-V6.3-SFT-adapter.pt C1-V6.3-SFT-adapter-mid.pt C1-V6.3-SFT-adapter-75.pt "
        "C1-V6.3-ARCE-PREDS-*.jsonl C1-V6.3-DEV-PREDS-*.jsonl C1-V6.3-VAL-PREDS-*.jsonl "
        "C1-V6.3-IFEVAL-GEN-*.jsonl C1-V6.3-TOOLCALL-GEN-*.jsonl C1-V6.3-MBPP-GEN-*.jsonl "
        "c1-v6.3-worker.log WORKER-HEARTBEAT.json GUARD-HEARTBEAT.json); "
        "existing=(); for f in \"${cand[@]}\"; do [[ -e \"$f\" ]] && existing+=(\"$f\"); done; "
        "if (( ${#existing[@]} > 0 )); then tar -czf - \"${existing[@]}\"; fi"
    )
    return shlex.join(['bash', '-c', tar_sh])


def execute(auth_path, output):
    import c1_v6_3_driver
    a = c1_v6_3_driver.approval(auth_path)
    created = float(a['contract_created_epoch'])
    now = time.time()
    if not 0 <= now - created <= 900:
        raise ValueError('fresh contract creation-time binding required')
    initial_age = now - created
    prior_c1_v6_3 = float(a.get('prior_c1_v6_3_spent_usd', 0.0))
    prelaunch = float(a['prelaunch_upper_usd'])
    disk_tr = float(a['disk_traffic_upper_usd'])
    if prior_c1_v6_3 < 0 or prelaunch < 0 or disk_tr < 0 or prior_c1_v6_3 + prelaunch + disk_tr >= 0.30:
        raise ValueError('insufficient C1-v6.3 reserve')

    ssh = endpoint(a)
    provider = Provider()
    start = time.monotonic()
    out = Path(output)
    out.mkdir(exist_ok=False)
    remote = Path(a['remote_workdir'])
    iid = int(a['instance_id'])
    reason = 'not_started'
    preserved = False
    cleanup = None

    try:
        live = provider.get(iid)
        spent0 = prior_c1_v6_3 + prelaunch + disk_tr
        reason = guard_reason(a, live, initial_age, spent0)
        if reason:
            raise Stop(reason)

        def beat(spent, pid=None):
            hb = json.dumps({'nonce': a['guard_nonce'], 'spent_upper_usd': spent})
            pid_check = (
                f'alive=False\ntry:\n os.kill({int(pid)},0); alive=True\nexcept OSError:\n alive=False\n'
                if pid is not None else 'alive=True\n'
            )
            code = (
                'import os,sys,json,time; from pathlib import Path; '
                'd=json.loads(sys.stdin.read()); d["utc_epoch"]=time.time(); '
                'Path(sys.argv[1]).write_text(json.dumps(d)); '
                'p=Path(sys.argv[2]); r=Path(sys.argv[3]); '
                + pid_check +
                'print(json.dumps({"worker_hb":json.loads(p.read_text()) if p.exists() else None,"result_exists":r.exists(),"pid_alive":alive,"remote_now":time.time()}))'
            )
            cmd = shlex.join([
                a['remote_python'], '-c', code,
                str(remote / 'GUARD-HEARTBEAT.json'),
                str(remote / 'WORKER-HEARTBEAT.json'),
                str(remote / 'C1-V6.3-RESULT.json'),
            ])
            r = subprocess.run(ssh + [cmd], input=hb, text=True, capture_output=True, timeout=25, check=True)
            return json.loads(r.stdout)

        beat(spent0)
        launcher_code = (
            'import os, subprocess, sys; '
            'env = dict(os.environ); '
            'env.update({'
            '"CUBLAS_WORKSPACE_CONFIG": ":4096:8", '
            '"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", '
            '"HF_HUB_OFFLINE": "1", '
            '"TOKENIZERS_PARALLELISM": "false", '
            '"NLTK_DATA": sys.argv[2], '
            '"NYQO_C1_V6_3_GUARD_NONCE": sys.argv[3]'
            '}); '
            'f = open(sys.argv[6], "w"); '
            'p = subprocess.Popen([sys.argv[1], sys.argv[4], "--execute", "--base-b0", sys.argv[5], "--authorization", sys.argv[7]], '
            'cwd=os.path.dirname(sys.argv[4]), env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, '
            'start_new_session=True, close_fds=True); '
            'f.close(); print(p.pid)'
        )
        launch_cmd = shlex.join([
            a['remote_python'], '-c', launcher_code,
            a['remote_python'], str(remote / 'nltk_data'), a['guard_nonce'],
            str(remote / 'c1_v6_3_driver.py'), a['base_b0'],
            str(remote / 'c1-v6.3-worker.log'), str(remote / 'C1-V6.3-AUTHORIZATION.json'),
        ])
        r_launch = subprocess.run(ssh + [launch_cmd], capture_output=True, text=True, timeout=30, check=True)
        remote_pid = int(r_launch.stdout.strip().splitlines()[-1])
        print(f'LAUNCHED_REMOTE_DETACHED_PID={remote_pid}', flush=True)

        last_api_poll = time.monotonic()
        api_fail_streak = 0
        beat_fail_streak = 0
        hb_resp = beat(spent0, pid=remote_pid)
        while True:
            elapsed = initial_age + time.monotonic() - start
            if time.monotonic() - last_api_poll >= 60.0:
                try:
                    live = provider.get(iid)
                    api_fail_streak = 0
                except Exception:
                    api_fail_streak += 1
                    if api_fail_streak >= 3:
                        raise
                last_api_poll = time.monotonic()
            live_dph = live.get('dph_total', 0.60) if isinstance(live, dict) else 0.60
            rate_upper = min(0.60, max(float(a['hourly_usd']), float(live_dph)) * 1.05)
            spent = prior_c1_v6_3 + prelaunch + disk_tr + rate_upper * (elapsed - initial_age) / 3600.0
            alive = hb_resp.get('pid_alive', False)
            res_ok = hb_resp.get('result_exists', False)
            age = 0 if time.monotonic() - start < 240 else worker_age(a, hb_resp.get('worker_hb'), hb_resp.get('remote_now', float('nan')))
            reason = guard_reason(
                a, live, elapsed, spent,
                heartbeat_age=age if alive else 0,
                worker_done=(not alive and res_ok),
                worker_failed=(not alive and not res_ok),
            )
            whb = hb_resp.get('worker_hb') or {}
            (out / 'live.json').write_text(json.dumps({
                'elapsed': round(elapsed, 1), 'spent_upper_usd': round(spent, 4),
                'rate_upper_usd_h': round(rate_upper, 4),
                'reason': reason, 'instance_id': iid, 'remote_pid': remote_pid,
                'worker_stage': whb.get('stage'), 'pid_alive': alive, 'result_exists': res_ok,
            }))
            if reason:
                break
            time.sleep(20)
            try:
                hb_resp = beat(spent, pid=remote_pid)
                beat_fail_streak = 0
            except Exception:
                beat_fail_streak += 1
                if beat_fail_streak >= 4:
                    raise
    except Exception as exc:
        reason = type(exc).__name__ + ':' + str(exc)
    finally:
        try:
            remote_tar_cmd = build_tar_cmd(a['remote_workdir'])
            with (out / 'artifacts.tar.gz').open('wb') as f:
                r = subprocess.run(ssh + [remote_tar_cmd], stdout=f, stderr=subprocess.PIPE, timeout=300)
            preserved = (r.returncode == 0) and (out / 'artifacts.tar.gz').stat().st_size > 100
        except Exception:
            preserved = False
        cleanup = teardown(provider, a)
        (out / 'CLOSEOUT.json').write_text(json.dumps({
            'reason': reason, 'preserved': preserved, 'cleanup': cleanup,
            'seconds': time.monotonic() - start,
        }, indent=2) + '\n')
    if not cleanup['verified_absent']:
        raise Stop('owned C1-v6.3 contract teardown UNVERIFIED')
    return reason


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--execute', action='store_true')
    p.add_argument('--authorization', default='C1-V6.3-AUTHORIZATION.json')
    p.add_argument('--output', default='c1-v6.3-output')
    a = p.parse_args()
    if a.execute:
        print(execute(a.authorization, a.output))
    else:
        print(json.dumps({
            'mode': 'DRY_ONLY', 'stage': 'C1_V6_3_CONTROL',
            'hard_cap_usd': HARD_CAP_USD, 'early_reserve_usd': EARLY_SPEND_RESERVE_USD,
            'wall_reserve_s': WALL_RESERVE_SECONDS,
        }, indent=2))
