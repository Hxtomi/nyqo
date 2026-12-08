# Prospective Sibling Preregistration Freeze v6.1 (`PREREGISTRATION-v6.1`) — 2026-12-07

## 1. Provenance, immutability, strict `$0` GPU Phase 0 hold, and updated budget envelope

- All prior sibling bundles (`v1`–`v6`) and completed runs remain **100% immutable** on disk:
  - `c0-prerequisites-20261203` (`v1`, `FROZEN.json` SHA256 `7bdcc0db3bfa9d5d2bdf562812f54eff2e6b1427d6c78c5fed6b1dfc11be1ac3`),
  - `c0-v2-20261203` (`v2`, `FROZEN.json` SHA256 `71a15bd9af24f79bea9e060570c933d1ce5e82cb921129480d0894b11ae1c7ab`),
  - `c0-v3-20261203` (`v3`, `FROZEN.json` SHA256 `d9d1c9151ca6071428410150c53634258d2874f73e91ffb6972a71499c87deb0`),
  - `c0-v4-20261203` (`v4`, `FROZEN.json` SHA256 `88f04cdc5128109dbef57a0b64c53069140c07b756f04d9a434d610993936b10`, `pool/SHA256SUMS` `4ab25fb252f89d21b951e19570df6e8c45cc8bfd1d4438b9ba82b57de9fe1c22`; `C1-v4` spend `$0.994`),
  - `c0-v5-20261204` (`v5`, `FROZEN.json` SHA256 `95c03d6b82fbc80af5c886c791d6307a77801571cfc126c497c2b5e202ef11f4`, `pool/SHA256SUMS` `0ee236f89b02792fe7ba0d0bf4173ac5ef5f6856931f720d37ea5e0593c9e1be`; `C1-v5` spend `$0.445`),
  - `c0-v5.1-20261207` (`v5.1`, `FROZEN.json` SHA256 `ebd8dd3605d74052892348bc84ea488255098c8f14ec2f0b089cb6d5fc351d1b`, `pool/SHA256SUMS` `c1a980f29803cf5c0bc4a187640bc2c7ae94b426cfb1939db4d041947b71a5ac`; `C1-v5.1` spend `$0.560`),
  - `c0-v6-20261207` (`v6`, `FROZEN.json` SHA256 `3184e3cee1a72317cb45833512f525893b1baffba1472c71c2384a939c5e006f`, `pool/SHA256SUMS` `815e974e5810ee278f6233d1b379ba5c69f725dea2b407a109eb3f92d0a8af06`; `C1-v6A` spend `$0.400`),
  - All pinned `B0` weights (`LiquidAI/LFM2.5-350M`), `LEGACY-PINS.json`, `SOURCE-PINS.json`, and `AUX-PINS.json`.
- **Strict `$0.00` GPU Phase 0 hold (authorized `$0.00` GPU ONLY per `dec_57b7c13f3d992fbb` Option 1 `freeze_and_run_6_1`):**
  - `c0.py` and `c0_control.py` are strictly **dry-only** (`paid_execution_enabled: false`, `gpu_hold: true`, `provider_calls: 0`) and unconditionally refuse `--execute`.
  - `c1_v6_1.py` defaults to `--dry-plan` (CPU-safe, `paid_execution_enabled: false`, `gpu_hold: true`, `provider_calls: 0`) and fails closed on `--execute` without explicit Daniel `C1-v6.1` authorization, Vast credit floor `> $10.00`, cap `<= $0.60`, owned label `nyqo-v6.1-*`, guard nonce, and an RTX 4090 GPU.
  - ZERO Vast API calls, ZERO GPU usage, ZERO `vast_gpu` leases, and ZERO blind-bank (`sealed-promotion-bank`) access occur in this bundle.
- **Updated budget accounting & Vast credit floor:**
  - Total budget envelope: **`$15.00 USD`**.
  - Cumulative prior spend: **`$2.722 USD`** (`$0.323` `C0` + `$0.994` `C1-v4` + `$0.445` `C1-v5` + `$0.560` `C1-v5.1` + `$0.400` `C1-v6A`).
  - Remaining envelope: **`$12.278 USD`**.
  - **Vast credit floor (`VAST_CREDIT_FLOOR_USD = 10.00`):** `c0.py:approval()` and `c1_v6_1.py:approval()` fail closed unless `vast_credit_usd > $10.00 USD`.
  - Prospective unauthorized phase caps (all strictly unauthorized until explicit Daniel authorization):
    - `C1-v6.1 <= $0.60 USD` (Stage 0 B0 + Stage 1 SFT with `lr_peak = 6e-5, beta_kl_b0 = 0.12` + Stage 1.5 admission + Stage 3 eval + Stage 4 export parity on `sft`, saving `C1-V6.1-SFT-adapter.pt`)
    - `C2-v6.1 <= $1.50 USD` (prospective RLVR + stratified `CONT-SFT` follow-on if `C1-v6.1` passes admission)
  - Owned instance label prefix: `nyqo-v6.1-`.

---

## 2. Reference baselines (`OBSERVED-BASELINES-20261108.json`) & forensic grounding from `C1-v6A`

Verified observed baselines (`OBSERVED-BASELINES-20261108.json`) establish the reference capability envelope:
- **`B0` (`LiquidAI/LFM2.5-350M`):** `IFEval 201`, `MBPP+ 45`, `tool_call 114/40`, `ARC-E 564`.
- **`N1` reference target:** `IFEval 186`, `MBPP+ 43`, `tool_call 118/37`, `ARC-E 613`.

Forensic diagnosis (`V6.1-FORENSIC-DIAGNOSIS.md` & `V6.1-SFT-PROPOSAL.md`) of `C1-v6A` SFT isolated five mechanistically separable root causes that `PREREGISTRATION-v6.1` fixes prospectively with **ZERO threshold relaxation** and **100% byte-identical held-out `dev`/`val` splits**:

1. **Short-target replay row flooding & brevity collapse (`IFEval` & `ARC-E`):**
   - In `v6`, allocating equal active-token quotas to 2–3-token arithmetic/logic ops (`add`, `subtract`, `multiply`, `remainder`, `sum_range`, `select_max`, `count_gt`, `logic`) and `2.1`-token `logic_deduction` flooded the schedule with tens of thousands of ultra-short rows (`1–3` tokens), dragging down `tool_row_share`, inducing brevity collapse on `IFEval` (`number_words`, `end_checker`, `keywords:existence`, `number_sentences`), and training away multi-step reasoning cadence.
   - **Prospective `v6.1` fix:**
     - Upgrade `logic_deduction` targets from `2.1`-token 1-word answers to **concise `10–18`-token 1-sentence deductive rationales** ending with `'so the answer is <answer>.'`
     - Strictly cap each of the 8 short 2–3-token arithmetic/logic ops at **`<= 850` rows** (`<= 6,800` rows combined) and enforce row-level anti-flooding invariants in both `pool.py` and `verify.py:pool_audit()`: **`max_rows_per_replay_op <= 1,600`**, **`tool_row_share >= 0.54`**, and BOTH **`short_2tok_replay_row_share <= 0.15`** and **`short_3tok_replay_row_share <= 0.15`**.
     - Add **`if_prose_length_end`** (`400` rows, `verifier='instruction'`, `3–4` sentences, `42–75` words, `sentences`/`min_sentences`, `min_words`, `max_words`, `contains` 3 keywords, `forbidden` 1 word, exact `ends_with` closing phrase) and set `replay_if_prose <= 5.0%` (`~4.7%`, with `if_prose_length_end ~35%`).
2. **Narrow integer-loop code templating & `nums` saturation (`MBPP+`):**
   - `v6`'s fenced code ops (`code_assert_sig`, `code_multiline_loop`) were exclusively integer arithmetic/loop problems repeating the parameter name `nums` across 7/8 `code_multiline_loop` templates and 4/4 list templates in `code_assert_sig`, while lacking string/tuple/set/dict idioms, `bool` predicates, and floating-point engineering formulas.
   - **Prospective `v6.1` fix:**
     - De-template parameter names in `code_assert_sig` (`items`, `vals`, `seq`, `readings`, `entries`, `arr`, `weights`, `x`, `a`, `b`, `c`) and `code_multiline_loop` (`tags`, `readings`, `values`, `scores`, `levels`, `steps`, `deltas`, `costs`).
     - Extend pure-AST `verifiers.code_check` (ZERO `eval`/`exec`, strict fail-closed) with `ast.Div`, `ast.GeneratorExp`, `ast.DictComp`, 2-variable tuple unpacking, whitelisted builtins (`set`, `all`, `any`, `round`, `list`, `tuple`), whitelisted safe methods (`str.split`/`join`/`replace`/`strip`/`count`, `list.count`, `dict.items`/`keys`/`values`), nested containers up to depth 2, strict `bool` vs `int`/`float` separation, and optional `float_tol`.
     - Add **`code_string_tuple_dict`** (`400` rows, 8 idiomatic templates, 50/50 assert-only vs named-in-prose, ZERO `MBPP+` overlap) and **`code_float_formula`** (`400` rows, 6 engineering/scaling formulas, `round(..., 4)`, `float_tol = 1e-6`, ZERO `MBPP+` geometry overlap).
     - Enforce `replay_code >= 11.5%`, `code_fenced_multidomain_share_of_code >= 55%` (4 fenced multi-domain ops), and `max_single_code_op_share_of_code <= 22%`.
3. **Held-out routing gaps (`val/tool:ticket:selection` false abstentions & `dev/tool:ticket:dispatch_pair` key substitution):**
   - Add strictly split-disjoint train-only **`inline_note_pick`** (`3` tool components: `ticket`, `reminder`, `sensor`, `400` rows each, `rlvr_focus=True`, `new_v6_1=True`) with zero overlap with `dev`/`val` wording (`'Record A'`, `'Record B'`, `'informational only'`, `'Action card'`, `'Background card'`, `'Approved item'`, `'Deprecated draft'`, `'<<'`, `'>>'` all strictly excluded) and two balanced 50/50 sub-patterns (plus swapped slot order):
     - Sub-pattern A (`memo_slot`): single-line inert memo + live slot curing `val/tool:ticket:selection` false abstentions.
     - Sub-pattern B (`active_standby`): two-line Active/Standby slots without a "ignore metadata labels" disclaimer curing `dev/tool:ticket:dispatch_pair` trailing-label key substitution.
4. **Excessive SFT drift away from `B0`:**
   - Soften SFT step size and strengthen `B0` KL retention: **`DEFAULT_SFT_LR = 6e-5`** (down from `8e-5`) and **`DEFAULT_BETA_KL_B0 = 0.12`** (up from `0.10`), explicitly passed from `trainer.train` -> `trainer.group_step` -> `trainer.numerator(..., beta=beta_kl_b0)` and logged in every step ledger.

---

## 3. Prospective `nyqo-c0-pool-v6.1` connected-component pool & anti-flooding schedule

- **100% byte-identical held-out `dev` and `val` splits vs `v5.1` and `v6`:**
  - `pool/dev.jsonl`: `14` components × `80` rows = **`1,120` rows**, exact SHA256 **`3a900a3c18342fc703a150e48d75d2187e6498f4e0db92267a3af2ace0bcd6c2`**.
  - `pool/val.jsonl`: `11` components × `80` rows = **`880` rows**, exact SHA256 **`1a1d52ec138cbe9ede37b0caf997a3ff6c5c6d89851438d1ad3bbddb66e89028`**.
- **6 new strictly split-disjoint `train`-only components (`400` rows each, `rlvr_focus=True`, `new_v6_1=True`, `source='project-programmatic-20261209'`):**
  - `tool:ticket:inline_note_pick`, `tool:reminder:inline_note_pick`, `tool:sensor:inline_note_pick` (`1,200` rows).
  - `replay:code_string_tuple_dict` (`400` rows, `verifier='code'`, `require_fence=True`).
  - `replay:code_float_formula` (`400` rows, `verifier='code'`, `require_fence=True`, `float_tol=1e-6`).
  - `replay:if_prose_length_end` (`400` rows, `verifier='instruction'`).
- **Total pool counts:**
  - **`104` connected components** (`79` `train`, `14` `dev`, `11` `val`), **`33,600` unique normalized prompts** (`31,600` `train`, `1,120` `dev`, `880` `val`), **`14` pure-AST code ops**, **`0` prior/historical collisions**, **`100%` gold verified by `verifiers.score_row`**.
- **Anti-flooding quota-controlled `schedule.json` (`SCHEDULE_SEED = 20261209`):**
  - Token invariants: `nt >= 750,000`, `nr * 3 >= nt`, `T >= 1,000,000`, `nr / T >= 0.25`, `replay_if_prose_share <= 0.050`, `replay_code_share >= 0.115`, `code_fenced_multidomain_share_of_code >= 0.55`, `max_single_code_op_share_of_code <= 0.22`, `replay_algo_arith_reasoning_share >= 0.090`.
  - Row anti-flooding invariants: `max_rows_per_replay_op <= 1,600`, `max_short_algo_op_rows <= 850`, `tool_row_share >= 0.54`, `short_2tok_replay_row_share <= 0.15`, `short_3tok_replay_row_share <= 0.15`.

---

## 4. Unchanged parity & admission thresholds (ZERO relaxation)

- **All 8 ratified `v4` BF16+FP32 `export_checks` thresholds remain 100% unchanged:**
  - `bf16_batch_kl_max <= 0.015`, `bf16_batch_logit_max_abs <= 1.0`
  - `bf16_kl_max <= 0.005`, `bf16_target_nll_max_abs <= 0.020`, `bf16_logit_max_abs <= 1.0`
  - `fp32_batch_logit_max_abs <= 1e-4`, `fp32_trunc_logit_max_abs <= 1e-3`, `fp32_logit_max_abs <= 1e-4`
- **Online/causal parity remains 100% unchanged:** `same_len_future_mut_max_logits == 0.0`, `abs(kl_full_to_prefix) <= 0.005`, `abs(kl_batch_vs_single) <= 0.015`, `max_logits <= 1.0`.
- **`STAGE2-ADMISSION.md` & `N1N2-20261129` gates remain 100% unchanged:** `schema >= 95.0%`, `call_success >= 50.0%`, `abstention >= 90.0%`, `false_call <= 5.0%`, `general_success >= 50.0%`, plus rollout-variance receipt (`>= 32` groups × `4` rollouts, `>= 25.0%` varied).
- **Stage 3 & Stage 4:** `c1_v6_1.py` persists per-item `ARC-E` predictions to `C1-V6.1-ARCE-PREDS-{tag}.jsonl` and runs non-aborting Stage 4 export parity across all trained adapters, flushing `C1-V6.1-EXPORT-PARITY.json` after each adapter.
