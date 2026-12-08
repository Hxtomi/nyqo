import json
import tempfile
import time
import unittest
from pathlib import Path

import c1_v6_3_control
import c1_v6_3_driver


class FakeProvider:
    def __init__(self, fail=False):
        self.rows = {
            888: {'id': 888, 'label': 'nyqo-v6.3-test'},
            100001: {'id': 100001, 'label': 'other-team-workload-a'},
            100002: {'id': 100002, 'label': 'other-team-workload-b'},
            100003: {'id': 100003, 'label': 'other-team-workload-c'},
        }
        self.calls = []
        self.fail = fail

    def get(self, i):
        return self.rows.get(i)

    def destroy(self, i):
        self.calls.append(i)
        if not self.fail:
            self.rows.pop(i, None)


class Tests(unittest.TestCase):
    def test_dry_plan_and_scope(self):
        pl = c1_v6_3_driver.plan()
        self.assertEqual(pl['phase'], 'C1-v6.3')
        self.assertTrue(pl['stage1_only'])
        self.assertFalse(pl['rlvr_enabled'])
        self.assertFalse(pl['cont_sft_enabled'])
        self.assertFalse(pl['paid_execution_enabled'])
        self.assertEqual(pl['vast_credit_floor_usd'], 8.0)
        self.assertEqual(pl['hard_cap_usd'], 0.60)
        self.assertEqual(pl['manifest']['sft']['lr_peak'], 6e-5)
        self.assertEqual(pl['manifest']['sft']['warmup_steps'], 40)
        self.assertEqual(pl['manifest']['sft']['lr_min'], 6e-6)
        self.assertEqual(pl['manifest']['sft']['weight_decay'], 0.80)
        self.assertEqual(pl['manifest']['sft']['beta_kl_b0'], 0.12)

    def test_approval_fail_closed(self):
        w = c1_v6_3_driver.W
        base = {
            'approved_by': 'Daniel',
            'phase': 'C1-v6.3',
            'approval_message_id': 'dec_0858f6582c249513',
            'expires_at': time.time() + 3600,
            'freeze_sha256': c1_v6_3_driver.sha(w / 'FROZEN.json'),
            'pool_manifest_sha256': c1_v6_3_driver.sha(w / 'pool/SHA256SUMS'),
            'c1_v6_3_manifest_sha256': c1_v6_3_driver.sha(w / 'C1-V6.3-MANIFEST.json'),
            'instance_id': 888,
            'label': 'nyqo-v6.3-seed1',
            'hourly_usd': 0.45,
            'prior_spent_usd': 3.456,
            'budget_usd': 0.60,
            'vast_credit_usd': 9.90,
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'auth.json'
            p.write_text(json.dumps(base))
            self.assertEqual(c1_v6_3_driver.approval(p)['phase'], 'C1-v6.3')
            for bad in (
                {'phase': 'C1-v6.2'},
                {'budget_usd': 0.61},
                {'vast_credit_usd': 8.59},
                {'vast_credit_usd': 8.00},
                {'label': 'nyqo-v6.2-seed1'},
                {'c1_v6_3_manifest_sha256': '0' * 64},
                {'hourly_usd': 0.61},
                {'prior_spent_usd': 3.455},
            ):
                p.write_text(json.dumps(dict(base, **bad)))
                with self.assertRaises(ValueError):
                    c1_v6_3_driver.approval(p)

    def test_control_guard_and_owned_only_teardown(self):
        a = {'instance_id': 888, 'label': 'nyqo-v6.3-test'}
        live = {'id': 888, 'label': 'nyqo-v6.3-test', 'dph_total': 0.45}
        self.assertIsNone(c1_v6_3_control.guard_reason(a, live, 600, 0.20))
        self.assertEqual(c1_v6_3_control.guard_reason(a, live, 3600, 0.20), 'deadline_reserve')
        self.assertEqual(c1_v6_3_control.guard_reason(a, live, 600, 0.50), 'spend_reserve')
        self.assertEqual(c1_v6_3_control.guard_reason(a, live, 600, 0.20, heartbeat_age=301), 'worker_heartbeat')
        self.assertEqual(c1_v6_3_control.guard_reason(a, dict(live, label='other-team-workload-c'), 10, 0.05), 'identity')

        fp = FakeProvider()
        res = c1_v6_3_control.teardown(fp, a)
        self.assertTrue(res['verified_absent'])
        self.assertEqual(fp.calls, [888])
        for protected_id in (100001, 100002, 100003):
            self.assertIn(protected_id, fp.rows)

    def test_tar_cmd_preserves_required_v6_3_artifacts(self):
        cmd = c1_v6_3_control.build_tar_cmd('/workspace/c1-v6.3')
        for name in (
            'C1-V6.3-RESULT.json',
            'C1-V6.3-SFT-adapter.pt',
            'C1-V6.3-SFT-adapter-mid.pt',
            'C1-V6.3-SFT-adapter-75.pt',
            'C1-V6.3-ARCE-PREDS-*.jsonl',
            'C1-V6.3-EXPORT-PARITY.json',
            'C1-V6.3-MBPP-GEN-*.jsonl',
            'C1-V6.3-STAGE2-ADMISSION.json',
        ):
            self.assertIn(name, cmd)


if __name__ == '__main__':
    unittest.main()
