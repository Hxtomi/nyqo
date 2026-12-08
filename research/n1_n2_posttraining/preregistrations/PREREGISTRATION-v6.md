# Prospective Sibling Preregistration Freeze v6 (`PREREGISTRATION-v6`) — 2026-12-07

## 1. Provenance, immutability, strict `$0` GPU hold, and updated budget envelope

- All prior sibling bundles and completed runs remain **100% immutable** on disk:
  - `c0-prerequisites-20261203` (`v1`, `FROZEN.json` SHA256 `7bdcc0db3bfa9d5d2bdf562812f54eff2e6b1427d6c78c5fed6b1dfc11be1ac3`),
  - `c0-v2-20261203` (`v2`, `FROZEN.json` SHA256 `71a15bd9af24f79bea9e060570c933d1ce5e82cb921129480d0894b11ae1c7ab`),
  - `c0-v3-20261203` (`v3`, `FROZEN.json` SHA256 `d9d1c9151ca6071428410150c53634258d2874f73e91ffb6972a71499c87deb0`),
  - `c0-v4-20261203` (`v4`, `FROZEN.json` SHA256 `88f04cdc5128109dbef57a0b64c53069140c07b756f04d9a434d610993936b10`, `pool/SHA256SUMS` `4ab25fb252f89d21b951e19570df6e8c45cc8bfd1d4438b9ba82b57de9fe1c22`; `C1-v4` spend `$0.994`),
  - `c0-v5-20261204` (`v5`, `FROZEN.json` SHA256 `95c03d6b82fbc80af5c886c791d6307a77801571cfc126c497c2b5e202ef11f4`, `pool/SHA256SUMS` `0ee236f89b02792fe7ba0d0bf4173ac5ef5f6856931f720d37ea5e0593c9e1be`; `C1-v5` spend `$0.445`),
  - `c0-v5.1-20261207` (`v5.1`, `FROZEN.json` SHA256 `ebd8dd3605d74052892348bc84ea488255098c8f14ec2f0b089cb6d5fc351d1b`, `pool/SHA256SUMS` `c1a980f29803cf5c0bc4a187640bc2c7ae94b426cfb1939db4d041947b71a5ac`; `C1-v5.1` spend `$0.560`),
  - All pinned `B0` weights (`LiquidAI/LFM2.5-350M`), `LEGACY-PINS.json`, `SOURCE-PINS.json`, and `AUX-PINS.json`.
- **Strict `$0.00` GPU hold (authorized `$0.00` GPU ONLY per `dec_f51fb6ca3a53735d`):**
  - `c0.py` and `c0_control.py` are strictly **dry-only** (`paid_execution_enabled: false`, `gpu_hold: true`, `provider_calls: 0`) and unconditionally refuse `--execute`.
  - `c1_v6.py` defaults to `--dry-plan` (CPU-safe, `paid_execution_enabled: false`, `gpu_hold: true`, `provider_calls: 0`) and fails closed on `--execute` without explicit Daniel authorization, valid phase/mode binding, guard nonce, Vast credit floor, and an RTX 4090 GPU.
  - ZERO Vast API calls, ZERO GPU usage, ZERO `vast_gpu` leases, and ZERO blind-bank (`sealed-promotion-bank`) access occur in this bundle.
- **Updated budget accounting & Vast credit floor:**
  - Total budget envelope: **`$15.00 USD`**.
  - Cumulative prior spend: **`$2.322 USD`** (`$0.323` `C0` + `$0.994` `C1-v4` + `$0.445` `C1-v5` + `$0.560` `C1-v5.1`).
  - Remaining envelope: **`$12.678 USD`**.
  - **Vast credit floor (`VAST_CREDIT_FLOOR_USD = 10.00`):** `c0.py:approval()` and `c1_v6.py:approval()` fail closed unless `vast_credit_usd > $10.00 USD`.
  - Prospective unauthorized phase caps (all strictly unauthorized until fresh explicit approval from Daniel):
    - `C1-v6A <= $0.60 USD` (Option 6A: Stage 1 SFT + Stage 1.5 admission + Stage 3 eval + Stage 4 export parity on `sft`, saving `C1-V6A-SFT-adapter.pt`)
    - `C1-v6B <= $1.20 USD` (Option 6B: full Stages 0–4 incl. Stage 2A rebalanced RLVR + Stage 2B stratified active-wall-matched `CONT-SFT`)
    - `C1-v6B-resume <= $0.60 USD` (Option 6B checkpoint-resume from saved `C1-V6A-SFT-adapter.pt`)
    - `C2-v6A <= $1.50 USD`
    - `C2-v6B <= $2.40 USD`
  - Owned instance label prefix: `nyqo-v6-`.

---

## 2. Forensic grounding from `C1-v5.1`

Post-mortem analysis of `C1-v5.1` isolated four concrete, mechanistically separable failure modes that `PREREGISTRATION-v6` addresses prospectively with ZERO threshold relaxations and 100% byte-identical held-out `dev`/`val` splits:

1. **`MBPP+` `wrong_name` & 1-line raw-code collapse:**
   - All 6 legacy/v5 `train` code ops emitted raw 1-line `def f_i(...): return ...` functions without markdown fences and always explicitly named the function in the prose prompt. Under 1M-token SFT, the adapter biased toward unfenced 1-line code and ignored function names embedded only inside `assert ...` lines, hurting `MBPP+` `format_compliant_pass@1` and `wrong_name` errors.
   - **Prospective `v6` fix:** Extend `verifiers.code_check` to a bounded multi-statement pure-AST interpreter (ZERO `eval`/`exec`) with optional strict `require_fence=True` markdown code-block enforcement, and add two `train`-only fenced multi-line code ops (`code_assert_sig` — function name ONLY inside an embedded `assert <ExactName>(...) == ...` line across 8 camelCase/Mixed_Snake/snake_case templates — and `code_multiline_loop` — 6–10 line imperative functions with loops, conditionals, accumulators, dicts, and `[]` edge-case guards). Allocate `>= 11.5%` of total active exposure tokens to `replay_code`, with `>= 40%` (target `~52%`) of `replay_code` from these two fenced multi-line ops.
2. **`ARC-E` prose-token dilution & missing deductive reasoning replay:**
   - Unstratified random replay sampling in `v5.1` over-weighted long-target `if_prose_*` examples relative to concise algorithmic/reasoning ops, diluting general deductive reasoning and inflating prose replay share while offering no per-item `ARC-E` prediction receipts for paired analysis.
   - **Prospective `v6` fix:** Cap `replay_if_prose` (`if_prose_kw`, `if_prose_bullets`, `if_prose_caps`) at **`<= 4.5%`** of total exposure tokens (`T`) via explicit quota-controlled scheduling (while lifting `if_prose_caps` to `~40%` of `replay_if_prose` to strengthen `dev/if_prose_upper`), add `logic_deduction` (`400` synthetic multi-step deductive/quantitative QA rows with crisp 1–3 token exact answers and zero benchmark overlap), allocate **`>= 9.0%`** of `T` to `replay_algo_arith_reasoning` (`~22%` `logic_deduction`), and persist per-item `ARC-E` predictions to **`C1-V6-ARCE-PREDS-{tag}.jsonl`** for every evaluated checkpoint in Stage 3.
3. **Stage 2A RLVR collapse (`T=1.0` 60.9% invalid + `false_abstain=-0.5` GRPO inversion + `beta_b0=0.08` prose KL drift):**
   - At sampling temperature `T = 1.0`, `60.9%` of RLVR rollouts were schema-invalid (`r = -1.5`). Because `v5.1` rewarded `false_abstain = -0.5` while `invalid = -1.5` and `wrong_call = -1.0`, centered GRPO (`adv = r - mean(r)`) routinely assigned **strictly positive advantage (`adv > 0`) to false abstentions** whenever a group contained invalid or wrong-call rollouts! Simultaneously, `beta_b0 = 0.08 > beta_sft = 0.05` pulled RLVR away from the converged SFT distribution toward `B0`, causing `rlvr` to trip `prose_bf16_kl = 0.00553 > 0.005` while `C1-v5.1`'s Stage 4 aborted before checking `cont_sft` (later verified on CPU to pass all 8 standard `v4` gates and `prose_bf16_kl = 0.00175 <= 0.005`).
   - **Prospective `v6` fix:**
     - Rebalance `verifiers.tool_reward` so **`false_abstain = -1.5`** (equal to `invalid = -1.5` and strictly below `wrong_call = -1.0`). On any `call` prompt, `-1.5` is the global minimum reward (`{-1.5, -1.0, +1.0}`), so centered GRPO mathematically **can NEVER assign `adv > 0` to a false abstention** (`-1.5 - mean(r) <= 0` always).
     - Tighten RLVR sampling to **`temperature = 0.7, top_p = 0.95, top_k = 0`** to slash invalid-JSON entropy noise.
     - Rebalance dual-KL anchoring to **`beta_sft = 0.10, beta_b0 = 0.04`** (stronger SFT anchor, lighter B0 pull) to prevent prose KL drift.
     - Make Stage 4 export parity **non-aborting across all trained adapters** (`run_stage4_export_suite`): always measure & record `prose_bf16_kl`, `prose_bf16_nll`, `prose_bf16_kl_le_0_005`, `prose_bf16_nll_le_0_020`, and finish all 8 unchanged `v4` BF16+FP32 `export_checks` on EVERY trained adapter (`sft`, `rlvr`, `cont_sft`), flushing `C1-V6-EXPORT-PARITY.json` after each adapter.
4. **Remaining `card_envelope` surface-form brittleness & `dev/tool:sensor:quoted` `enabled=false` sensitivity:**
   - Diversify `train`-only `card_envelope` across 4 metadata tags (`Envelope ID`, `Audit ID`, `Dispatch ref`, `Batch tag`), 3 card header pairs (`Primary card`/`Reference card`, `Active entry`/`Note entry`, `Current item`/`Memo item` — zero overlap with `dev`/`val` wording), and 3 paired delimiters (`((...))`, `[[...]]`, `{{...}}` — zero overlap with `<<...>>`), and bias `enabled=False` on `2/3` of valid delimited `card_envelope` sensor rows.

---

## 3. Prospective `nyqo-c0-pool-v6` connected-component pool & active-token schedule

- **100% byte-identical held-out `dev` and `val` splits vs `v5.1`:**
  - `pool/dev.jsonl`: `14` components × `80` rows = **`1,120` rows** (`720` legacy `v4` + `400` `v5`), exact SHA256 **`3a900a3c18342fc703a150e48d75d2187e6498f4e0db92267a3af2ace0bcd6c2`** (asserted in both `pool.py` and `verify.py:pool_audit()`).
  - `pool/val.jsonl`: `11` components × `80` rows = **`880` rows** (`480` legacy `v4` + `400` `v5`), exact SHA256 **`1a1d52ec138cbe9ede37b0caf997a3ff6c5c6d89851438d1ad3bbddb66e89028`** (asserted in both `pool.py` and `verify.py:pool_audit()`).
- **3 new strictly split-disjoint `train`-only replay ops (`400` rows each, `rlvr_focus=True`, `new_v6=True`, `source='project-programmatic-20261208'`):**
  - `replay:code_assert_sig` (`400` rows, `verifier='code'`, `require_fence=True`, 8 assert-only-name templates).
  - `replay:code_multiline_loop` (`400` rows, `verifier='code'`, `require_fence=True`, 8 imperative 6–10 line loop templates with `[]` edge-case tests).
  - `replay:logic_deduction` (`400` rows, `verifier='exact'`, 8 synthetic multi-step deductive/quantitative templates).
- **Total pool counts:**
  - **`98` connected components** (`73` `train`, `14` `dev`, `11` `val`), **`31,200` unique normalized prompts** (`29,200` `train`, `1,120` `dev`, `880` `val`), **`12` code ops** (all pure-AST `verifier='code'`), **`0` prior/historical collisions**, **`100%` gold targets verified by `verifiers.score_row`**.
- **Exact quota-controlled active-token `schedule.json` (`SCHEDULE_SEED = 20261208`):**
  - Total exposure tokens `T = nt + nr >= 1,000,000`, `nt >= 750,000`, `nr * 3 >= nt`, `nr / T >= 0.25`.
  - **`replay_if_prose`** (`if_prose_kw`, `if_prose_bullets`, `if_prose_caps`): **`<= 4.5%`** of `T` (target `~4.1%`, with `if_prose_caps` `~40%`, `if_prose_kw` `~30%`, `if_prose_bullets` `~30%`).
  - **`replay_code`** (all 8 `train` code ops): **`>= 11.5%`** of `T` (target `~12.2%`), with **`>= 40%`** (target `~52%`, split evenly across `code_assert_sig` and `code_multiline_loop`) from the two fenced multi-line code ops.
  - **`replay_algo_arith_reasoning`** (all 17 remaining `train` replay ops incl. `logic_deduction`): **`>= 9.0%`** of `T` (target `~9.5%`, with `logic_deduction` `~22%` and the other 16 ops balanced).

---

## 4. `verifiers.py` (v6) specification

1. **Rebalanced `tool_reward(raw, expected)`:**
   - `exact = +1.0`, `wrong_call = -1.0`, **`false_abstain = -1.5`**, `invalid = -1.5`, `false_call = -2.0`.
   - Formula: `reward = 1. if exact else -2. if false else -1.5 if a['action']=='abstain' else -1.`.
   - Centered GRPO guarantee: on every `call` prompt, `min(possible rewards) = -1.5 = false_abstain`, so `adv(false_abstain) = -1.5 - mean(r) <= 0` for EVERY rollout group!
2. **Extended Pure-AST Multi-Statement `code_check(raw, spec)` (ZERO `eval`/`exec`):**
   - Optional strict single markdown fence check when `spec.get('require_fence', False)` is True (`re.fullmatch(r'```(?:python)?\n(.*?)\n```\n?', raw, re.DOTALL)` with zero outer prose and no inner triple backticks). When `require_fence` is False/absent (all 10 legacy/`v5` code ops), parses raw code identically to `v5.1`.
   - Bounded limits: `len(raw) <= 4096`, `len(list(ast.walk(f))) <= 200`, `steps <= 2048`, max `for` iterations `<= 64`, numeric `abs(v) <= 1e12`, container length (`list`/`dict`/`str`/`tuple`) `<= 32`, constant num `abs <= 1_000_000`, constant str `len <= 64`, `len(args) <= 4`, single top-level `FunctionDef` matching `spec['entry']`.
   - Supported statements: `Return`, `Assign` (`Name` or `Subscript`), `AugAssign` (`+=`, `-=`, `*=`), `If`, `For` (no `orelse`, bounded `list`/`str`/`tuple`/`range` `<= 64`), `Break`, `Continue`, `Expr` (ONLY whitelisted `list.append`).
   - Supported expressions: `Name`, `Constant`, `List`, `Dict` (`int`/`str` keys), `Tuple`, `Subscript` (index, non-zero-step slice, dict key), `BoolOp` (short-circuit `and`/`or`), `UnaryOp` (`-`, `+`, `not`), `BinOp` (`+`, `-`, `*`, `//`, `%` with zero check; `**` forbidden), `Compare` (single-op `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in` with strict `bool` vs `int` separation), `IfExp`, `ListComp` (single non-async generator, `0` or `1` `if` guard, no shadowing), whitelisted builtins (`abs`, `min`, `max`, `len`, `sum`, `range`, `sorted`), whitelisted non-dunder methods (`list.append`, `dict.get`, `str.lower`, `str.upper`).
   - Type-strict `values_equal`: `bool` never equals `int`/`float`; `list`, `tuple`, `dict`, `str` only match identical types. Fail-closed on `while`, `import`, `eval`, `exec`, `__import__`, `open`, `**`, division/mod by zero, attribute escapes, recursion, chained comparisons, wrong entry name, missing fence, or cap exceedance.

---

## 5. Training hyperparameters, prospective `c1_v6.py` CLI modes, and unchanged parity/admission gates

- **Adapter & SFT:** `RANK = 8`, `ALPHA = 4` (`scale = 0.5`), `92` target linear modules, `2,998,272` FP32 trainable parameters, `0` extra merged serving parameters, SFT peak learning rate **`lr_peak = 8e-5`** (`token_budget = 256`, `microbatch_size = 16`, `vocab_stream_chunk = 8192`).
- **Stage 2A Rebalanced Dual-KL GRPO:** `beta_sft = 0.10`, `beta_b0 = 0.04`, `temperature = 0.7`, `top_p = 0.95`, `top_k = 0`, `center_advantage = True`, `false_abstain = -1.5`, `max_new_tokens = 128`, `lr = 1e-5`, with `code_assert_sig`, `code_multiline_loop`, and `logic_deduction` naturally included in `focus_algo_code_replay`.
- **Stage 2B Stratified Active-Wall-Matched `CONT-SFT`:** `build_cont_sft_stream` preserves `v6`'s stratified replay token ratios (`if_prose <= 4.5%`, `code >= 11.5%`, `algo_arith_reasoning >= 9.0%`) while matching active Stage 2A RLVR wall time.
- **Prospective `c1_v6.py` CLI modes:**
  - Default `--dry-plan`: CPU-safe dry plan (`$0.00` GPU).
  - `--execute --stage1-only`: Option 6A (`phase == 'C1-v6A'`, cap `<= $0.60`), saves `C1-V6A-SFT-adapter.pt`, runs Stage 1.5 + Stage 3 + Stage 4 on `sft`.
  - `--execute --resume-sft-adapter <path>`: Option 6B checkpoint-resume (`phase in ('C1-v6B-resume', 'C1-v6B')`), loads saved SFT adapter and runs Stage 1.5 + Stage 2A + Stage 2B + Stage 3 + Stage 4 on ALL adapters.
  - `--execute` (default full Option 6B): `phase == 'C1-v6B'`, cap `<= $1.20`, runs Stages 0–4 end-to-end on ALL adapters.
  - Combining `--stage1-only` and `--resume-sft-adapter` fails closed (`ValueError`).
- **Stage 3 per-item `ARC-E` persistence:** Writes `C1-V6-ARCE-PREDS-{tag}.jsonl` (`item_id`, `split`, `winner`, `answerKey`, `correct`, `scores`, `protocol`) for every evaluated checkpoint.
- **Stage 4 non-aborting export parity & ZERO threshold relaxation:**
  - All 8 ratified `v4` BF16+FP32 `export_checks` thresholds remain **100% unchanged**:
    - `bf16_batch_kl_max <= 0.015`, `bf16_batch_logit_max_abs <= 1.0`
    - `bf16_kl_max <= 0.005`, `bf16_target_nll_max_abs <= 0.020`, `bf16_logit_max_abs <= 1.0`
    - `fp32_batch_logit_max_abs <= 1e-4`, `fp32_trunc_logit_max_abs <= 1e-3`, `fp32_logit_max_abs <= 1e-4`
  - Online/causal parity remains **100% unchanged**: `same_len_future_mut_max_logits == 0.0`, `abs(kl_full_to_prefix) <= 0.005`, `abs(kl_batch_vs_single) <= 0.015`, `max_logits <= 1.0`.
  - `STAGE2-ADMISSION.md` operational dev gate remains **100% unchanged**: `schema >= 95.0%`, `call_success >= 50.0%`, `abstention >= 90.0%`, `false_call <= 5.0%`, `general_success >= 50.0%`, plus rollout-variance receipt (`>= 32` groups × `4` rollouts, `>= 25.0%` varied). All `N1N2-20261129` promotion gates remain binding and unchanged.
  - Stage 4 always completes and flushes `C1-V6-EXPORT-PARITY.json` for every trained adapter without aborting on `prose_bf16_kl > 0.005` or `prose_bf16_nll > 0.020`.
