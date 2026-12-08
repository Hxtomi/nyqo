import json, tempfile, time, unittest
from pathlib import Path
from c0_control import guard_reason, teardown, endpoint, worker_age, dry_status
import c0, c0_control, c1_v6_3, pool


class Fake:
    def __init__(self, fail=False):
        self.rows = {123: {'id': 123, 'label': 'nyqo-v6.3-test'}, 999: {'id': 999, 'label': 'other-work'}}
        self.calls = []
        self.fail = fail

    def get(self, i):
        return self.rows.get(i)

    def destroy(self, i):
        self.calls.append(i)
        if not self.fail:
            self.rows.pop(i, None)


class Tests(unittest.TestCase):
    def setUp(self):
        self.a = {'instance_id': 123, 'label': 'nyqo-v6.3-test', 'stop_spend_upper_usd': 0.60}
        self.live = dict(self.a, id=123, dph_total=.5)

    def test_kill_matrix(self):
        self.assertIsNone(guard_reason(self.a, self.live, 10, .3))
        for kwargs, reason in [
            ({'elapsed': 2400}, 'deadline_reserve'),
            ({'spent_upper': 0.60}, 'spend_reserve'),
            ({'heartbeat_age': 46}, 'worker_heartbeat'),
            ({'worker_failed': True}, 'worker_failed'),
            ({'worker_done': True}, 'complete'),
        ]:
            values = dict(elapsed=10, spent_upper=.2)
            values.update(kwargs)
            self.assertEqual(guard_reason(self.a, self.live, **values), reason)
        for price in (.61, float('nan'), None):
            self.assertEqual(guard_reason(self.a, dict(self.live, dph_total=price), 0, 0), 'price')
        self.assertEqual(guard_reason(self.a, dict(self.live, label='other'), 0, 0), 'identity')

    def test_teardown_only_owned_and_verified(self):
        p = Fake()
        self.assertTrue(teardown(p, self.a)['verified_absent'])
        self.assertEqual(p.calls, [123])
        self.assertIn(999, p.rows)

    def test_failed_teardown_is_not_success(self):
        p = Fake(True)
        self.assertFalse(teardown(p, self.a)['verified_absent'])
        self.assertEqual(p.calls, [123] * 3)
        self.assertIn(999, p.rows)

    def test_identity_changed_refuses_destroy(self):
        p = Fake()
        p.rows[123]['label'] = 'other'
        self.assertFalse(teardown(p, self.a)['verified_absent'])
        self.assertEqual(p.calls, [])

    def test_no_shell_injection_endpoint(self):
        a = dict(ssh_host='agent@example.com', ssh_port=22, remote_workdir='/workspace/nyqo-v6.3', remote_python='/venv/bin/python', base_path='/cache/b0')
        endpoint(a)
        for value in ('-oProxyCommand=id', 'host;id', 'host x'):
            with self.assertRaises(ValueError):
                endpoint(dict(a, ssh_host=value))

    def test_missing_or_forged_heartbeat(self):
        a = dict(self.a, guard_nonce='test')
        hb = dict(nonce='test', instance_id=123, utc_epoch=10)
        self.assertEqual(worker_age(a, hb, 20), 10)
        self.assertEqual(worker_age(a, None, 20), float('inf'))
        self.assertEqual(worker_age(a, dict(hb, nonce='wrong'), 20), float('inf'))
        self.assertEqual(worker_age(a, dict(hb, utc_epoch=30), 20), float('inf'))
        self.assertEqual(worker_age(a, hb, float('nan')), float('inf'))

    def test_approval_fail_closed_v6_3(self):
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / 'FROZEN.json').write_text('{}')
            (dp / 'pool').mkdir()
            (dp / 'pool/SHA256SUMS').write_text('')
            old_w = c0.W
            c0.W = dp
            try:
                base = {
                    'approved_by': 'Daniel', 'phase': 'C1-v6.3', 'approval_message_id': 'msg-v6.3-1',
                    'expires_at': time.time() + 600, 'freeze_sha256': c0.sha(dp / 'FROZEN.json'),
                    'pool_manifest_sha256': c0.sha(dp / 'pool/SHA256SUMS'), 'instance_id': 42,
                    'label': 'nyqo-v6.3-1', 'hourly_usd': .5, 'prior_spent_usd': 3.456, 'budget_usd': 0.60,
                    'vast_credit_usd': 9.10,
                }
                p = dp / 'auth.json'
                p.write_text(json.dumps(base))
                self.assertEqual(c0.approval(p)['instance_id'], 42)
                for phase, cap in c0.PHASE_CAPS_USD.items():
                    ok = dict(base, phase=phase, budget_usd=cap, vast_credit_usd=8.00 + cap)
                    p.write_text(json.dumps(ok))
                    self.assertEqual(c0.approval(p)['phase'], phase)
                # Missing vast_credit_usd fails closed.
                no_credit = dict(base)
                del no_credit['vast_credit_usd']
                p.write_text(json.dumps(no_credit))
                with self.assertRaises(ValueError):
                    c0.approval(p)
                for bad in [
                    {'approved_by': 'agent'},
                    {'phase': 'C0'},
                    {'phase': 'C1-v6.2'},
                    {'phase': 'C1-v6A'},
                    {'phase': 'C3-v6.3'},
                    {'approval_message_id': ''},
                    {'expires_at': time.time() - 1},
                    {'freeze_sha256': '0' * 64},
                    {'pool_manifest_sha256': '0' * 64},
                    {'label': 'other-1'},
                    {'label': 'nyqo-v6.2-1'},
                    {'hourly_usd': .61},
                    {'phase': 'C1-v6.3', 'budget_usd': 0.61},
                    {'phase': 'C2-v6.3', 'budget_usd': 1.51},
                    {'prior_spent_usd': 3.455},
                    {'prior_spent_usd': 14.5, 'budget_usd': 0.6},
                    {'vast_credit_usd': 8.59},
                    {'vast_credit_usd': 8.00},
                    {'vast_credit_usd': 7.99},
                    {'phase': 'C2-v6.3', 'budget_usd': 1.50, 'vast_credit_usd': 9.49},
                    {'vast_credit_usd': None},
                    {'vast_credit_usd': True},
                    {'vast_credit_usd': '15.0'},
                ]:
                    q = dict(base, **bad)
                    p.write_text(json.dumps(q))
                    with self.assertRaises(ValueError):
                        c0.approval(p)
            finally:
                c0.W = old_w

    def test_dry_only_execute_refused_and_budget_accounting(self):
        st = dry_status()
        self.assertEqual(st['mode'], 'DRY_ONLY')
        self.assertFalse(st['paid_execution_enabled'])
        self.assertEqual(st['provider_calls'], 0)
        self.assertTrue(st['gpu_hold'])
        self.assertEqual(st['total_budget_envelope_usd'], 15.00)
        self.assertEqual(st['prior_spent_usd'], 3.456)
        self.assertEqual(st['remaining_budget_usd'], 11.544)
        self.assertEqual(st['vast_credit_floor_usd'], 8.00)
        self.assertEqual(st['owned_label_prefix'], 'nyqo-v6.3-')
        self.assertEqual(st['phase_caps_usd'], {'C1-v6.3': 0.60, 'C2-v6.3': 1.50})
        self.assertAlmostEqual(st['prior_spent_usd'] + st['remaining_budget_usd'], st['total_budget_envelope_usd'], places=6)
        with self.assertRaises(RuntimeError):
            c0.execute()
        with self.assertRaises(RuntimeError):
            c0_control.execute()

    def test_c1_v6_3_approval_fail_closed(self):
        self.assertEqual(c1_v6_3.SFT_LR_PEAK, 6e-5)
        self.assertEqual(c1_v6_3.SFT_LR_MIN, 6e-6)
        self.assertEqual(c1_v6_3.SFT_WARMUP_STEPS, 40)
        self.assertEqual(c1_v6_3.SFT_WEIGHT_DECAY, 0.80)
        self.assertEqual(c1_v6_3.BETA_KL_B0, 0.12)
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / 'FROZEN.json').write_text('{}')
            (dp / 'pool').mkdir()
            (dp / 'pool/SHA256SUMS').write_text('')
            old_w = c1_v6_3.W
            c1_v6_3.W = dp
            try:
                base = {
                    'approved_by': 'Daniel', 'phase': 'C1-v6.3', 'approval_message_id': 'msg-v6.3-a',
                    'expires_at': time.time() + 600, 'freeze_sha256': c1_v6_3.sha(dp / 'FROZEN.json'),
                    'pool_manifest_sha256': c1_v6_3.sha(dp / 'pool/SHA256SUMS'), 'instance_id': 77,
                    'label': 'nyqo-v6.3-a', 'hourly_usd': .45, 'prior_spent_usd': 3.456, 'budget_usd': 0.60,
                    'vast_credit_usd': 8.60,
                }
                p = dp / 'auth.json'
                p.write_text(json.dumps(base))
                self.assertEqual(c1_v6_3.approval(p)['phase'], 'C1-v6.3')
                for bad in [
                    {'phase': 'C2-v6.3', 'budget_usd': 0.50},
                    {'phase': 'C1-v6.2'},
                    {'budget_usd': 0.61},
                    {'label': 'nyqo-v6.2-a'},
                    {'vast_credit_usd': 8.59},
                    {'vast_credit_usd': 8.00},
                    {'prior_spent_usd': 3.455},
                    {'approved_by': 'other'},
                ]:
                    p.write_text(json.dumps(dict(base, **bad)))
                    with self.assertRaises(ValueError):
                        c1_v6_3.approval(p)
            finally:
                c1_v6_3.W = old_w

    def test_c1_v6_3_focus_pools_and_cont_sft_antiflood_stream(self):
        synth_rows = []
        for idx in range(20):
            synth_rows.append({
                'id': f'tool:ticket:panel_pair:{idx}', 'kind': 'tool', 'active_target_tokens': 25,
                'meta': {'action': 'call' if idx % 2 == 0 else 'abstain', 'rlvr_focus': True},
            })
        op_lens = {
            'if_prose_bullets_freq': 225, 'if_prose_length_end': 61, 'if_prose_caps': 30, 'if_prose_kw': 19, 'if_prose_bullets': 29,
            'code_string_tuple_dict': 36, 'code_assert_sig': 44, 'code_multiline_loop': 66, 'code_float_formula': 39,
            'code_add': 14, 'code_product': 14, 'code_count': 14, 'code_scale': 20, 'code_linear': 17, 'code_piecewise': 25,
            'logic_deduction': 17,
            'sort': 10, 'squares': 13, 'json_record': 10, 'rotate_left': 12, 'swap_ends': 10, 'vec_step': 6, 'lowercase': 5, 'keyword_line': 5,
            'add': 2, 'subtract': 2, 'multiply': 3, 'remainder': 2, 'sum_range': 3, 'select_max': 2, 'count_gt': 2, 'logic': 2,
        }
        focus_ops = {op for op, sp, _, _, f, _, _, _ in pool.ALL_OPS if sp == 'train' and f}
        for op, tok_len in op_lens.items():
            ver = 'instruction' if op in pool.REPLAY_IF_PROSE_OPS else ('code' if op in pool.REPLAY_CODE_OPS else 'exact')
            for idx in range(4):
                synth_rows.append({
                    'id': f'replay:{op}:{idx}', 'kind': 'replay', 'active_target_tokens': tok_len,
                    'meta': {'oracle_operation': op, 'verifier': ver, 'rlvr_focus': op in focus_ops},
                })
        pools = c1_v6_3.build_rlvr_focus_pools(synth_rows)
        algo_code_ops = {r['meta']['oracle_operation'] for r in pools['focus_algo_code_replay']}
        prose_ops = {r['meta']['oracle_operation'] for r in pools['focus_prose_replay']}
        self.assertTrue({'code_assert_sig', 'code_multiline_loop', 'code_string_tuple_dict', 'code_float_formula', 'logic_deduction'} <= algo_code_ops)
        self.assertEqual(prose_ops, set(pool.REPLAY_IF_PROSE_OPS))

        stream, bd = c1_v6_3.build_cont_sft_stream(synth_rows, target_tokens=300000, seed=20261211)
        self.assertGreater(len(stream), 1000)
        self.assertGreaterEqual(bd['replay_share'], 0.25)
        self.assertLessEqual(bd['replay_if_prose_share'], 0.050)
        self.assertGreaterEqual(bd['replay_code_share'], 0.115)
        self.assertGreaterEqual(bd['code_fenced_multidomain_share_of_code'], 0.55)
        self.assertLessEqual(bd['max_single_code_op_share_of_code'], 0.22)
        self.assertGreaterEqual(bd['replay_algo_arith_reasoning_share'], 0.090)
        self.assertGreaterEqual(bd['tool_row_share'], 0.54)
        self.assertLessEqual(bd['short_2tok_replay_row_share'], 0.15)
        self.assertLessEqual(bd['short_3tok_replay_row_share'], 0.15)

    def test_c1_v6_3_arce_per_item_preds_format(self):
        row = {'id': 'ARC_1', 'split': 'test', 'answerKey': 'B'}
        scored = {'item_id': 'ARC_1', 'split': 'test', 'winner': 'B', 'correct': True, 'scores': [-1.2, -0.4, -2.1, -1.8], 'protocol': 'C'}
        rec = c1_v6_3.format_arce_pred_record(row, scored)
        self.assertEqual(set(rec), {'item_id', 'split', 'winner', 'answerKey', 'correct', 'scores', 'protocol'})
        self.assertEqual(c1_v6_3.ARCE_PREDS_PATTERN, 'C1-V6.3-ARCE-PREDS-{tag}.jsonl')
        with tempfile.TemporaryDirectory() as d:
            out_p = Path(d) / c1_v6_3.ARCE_PREDS_PATTERN.format(tag='sft')
            c1_v6_3.write_arce_preds(out_p, [rec])
            loaded = [json.loads(l) for l in out_p.read_text().splitlines()]
            self.assertEqual(loaded, [rec])

    def test_c1_v6_3_stage4_non_aborting_export_parity(self):
        calls = []

        def fake_load(path):
            calls.append(('load', path))
            return {'tag': path}

        def fake_prose(model, prose_probe, comp, device):
            tag = model['tag']
            calls.append(('prose', tag))
            if tag == 'rlvr.pt':
                return {'probe_id': prose_probe['id'], 'bf16_kl_max': 0.0062, 'bf16_target_nll_max_abs': 0.048, 'prose_bf16_kl': 0.0062, 'prose_bf16_nll': 0.048}
            return {'probe_id': prose_probe['id'], 'bf16_kl_max': 0.0014, 'bf16_target_nll_max_abs': 0.012, 'prose_bf16_kl': 0.0014, 'prose_bf16_nll': 0.012}

        def fake_export(model, std_probes, device, check_bf16=True, extra_fp32_rows=None):
            tag = model['tag']
            calls.append(('export', tag, len(extra_fp32_rows or [])))
            return {'bf16_kl_max': 0.0002, 'bf16_target_nll_max_abs': 0.001, 'fp32_logit_max_abs': 4e-5}

        std_probes = [{'id': 'tool:ticket:direct:0'}, {'id': 'replay:add:0'}]
        prose_probe = {'id': 'replay:if_prose_kw:0'}
        specs = [('sft', 'sft.pt'), ('rlvr', 'rlvr.pt'), ('cont_sft', 'cont_sft.pt')]

        with tempfile.TemporaryDirectory() as d:
            out_p = Path(d) / 'C1-V6.3-EXPORT-PARITY.json'
            res = c1_v6_3.run_stage4_export_suite(specs, fake_load, std_probes, prose_probe, 'cpu', out_p, prose_fn=fake_prose, export_fn=fake_export)
            self.assertTrue(res['all_adapters_completed'])
            self.assertEqual(res['adapters_evaluated'], ['sft', 'rlvr', 'cont_sft'])
            self.assertTrue(res['all_standard_8_v4_gates_pass'])
            self.assertFalse(res['results']['rlvr']['prose_bf16_kl_le_0_005'])
            self.assertTrue(res['results']['rlvr']['standard_8_v4_gates_pass'])
            self.assertTrue(res['results']['cont_sft']['standard_8_v4_gates_pass'])
            self.assertIn(('export', 'rlvr.pt', 1), calls)
            self.assertIn(('export', 'cont_sft.pt', 1), calls)

            def failing_export(model, std_probes, device, check_bf16=True, extra_fp32_rows=None):
                if model['tag'] == 'rlvr.pt':
                    raise AssertionError('simulated standard gate fail')
                return {'bf16_kl_max': 0.0002, 'fp32_logit_max_abs': 4e-5}
            out_p2 = Path(d) / 'C1-V6.3-EXPORT-PARITY-FAIL.json'
            res2 = c1_v6_3.run_stage4_export_suite(specs, fake_load, std_probes, prose_probe, 'cpu', out_p2, prose_fn=fake_prose, export_fn=failing_export)
            self.assertTrue(res2['all_adapters_completed'])
            self.assertFalse(res2['all_standard_8_v4_gates_pass'])
            self.assertFalse(res2['results']['rlvr']['standard_8_v4_gates_pass'])
            self.assertTrue(res2['results']['cont_sft']['standard_8_v4_gates_pass'])


if __name__ == '__main__':
    unittest.main()
