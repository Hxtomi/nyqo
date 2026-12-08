# Prospective Sibling Preregistration Freeze v6.3 (`PREREGISTRATION-v6.3`) — 2026-12-08

## 1. Provenance, immutability, strict `$0` GPU Phase 0 hold, and updated budget envelope

- All prior sibling bundles (`v1`–`v6.2`) and completed runs remain **100% immutable** on disk:
  - `c0-prerequisites-20261203` (`v1`, `FROZEN.json` SHA256 `7bdcc0db3bfa9d5d2bdf562812f54eff2e6b1427d6c78c5fed6b1dfc11be1ac3`),
  - `c0-v2-20261203` (`v2`, `FROZEN.json` SHA256 `71a15bd9af24f79bea9e060570c933d1ce5e82cb921129480d0894b11ae1c7ab`),
  - `c0-v3-20261203` (`v3`, `FROZEN.json` SHA256 `d9d1c9151ca6071428410150c53634258d2874f73e91ffb6972a71499c87deb0`),
  - `c0-v4-20261203` (`v4`, `FROZEN.json` SHA256 `88f04cdc5128109dbef57a0b64c53069140c07b756f04d9a434d610993936b10`, `pool/SHA256SUMS` `4ab25fb252f89d21b951e19570df6e8c45cc8bfd1d4438b9ba82b57de9fe1c22`; `C1-v4` spend `$0.994`),
  - `c0-v5-20261204` (`v5`, `FROZEN.json` SHA256 `95c03d6b82fbc80af5c886c791d6307a77801571cfc126c497c2b5e202ef11f4`, `pool/SHA256SUMS` `0ee236f89b02792fe7ba0d0bf4173ac5ef5f6856931f720d37ea5e0593c9e1be`; `C1-v5` spend `$0.445`),
  - `c0-v5.1-20261207` (`v5.1`, `FROZEN.json` SHA256 `ebd8dd3605d74052892348bc84ea488255098c8f14ec2f0b089cb6d5fc351d1b`, `pool/SHA256SUMS` `c1a980f29803cf5c0bc4a187640bc2c7ae94b426cfb1939db4d041947b71a5ac`; `C1-v5.1` spend `$0.560`),
  - `c0-v6-20261207` (`v6`, `FROZEN.json` SHA256 `3184e3cee1a72317cb45833512f525893b1baffba1472c71c2384a939c5e006f`, `pool/SHA256SUMS` `815e974e5810ee278f6233d1b379ba5c69f725dea2b407a109eb3f92d0a8af06`; `C1-v6A` spend `$0.400`),
  - `c0-v6.1-20261207` (`v6.1`, `FROZEN.json` SHA256 `3294bdd3dedf8526ade3291a05439661f51241becd249d0c62b4662894466345`, `pool/SHA256SUMS` `1b3f4588aff3b200469b695522181eec71ff260448962405e5e6d69a744b27e7`; `C1-v6.1` spend `$0.388`),
  - `c0-v6.2-20261207` (`v6.2`, `FROZEN.json` SHA256 `f2e7056987912f8903bc2184357300e5113178322df15e5c46a97ca4e82ed70e`, `pool/SHA256SUMS` `b308c0bfaa14bfab50c24309e89e74010eaa73641348b1e0075205f8a8b8cded`; `C1-v6.2` spend `$0.346`),
  - All pinned `B0` weights (`LiquidAI/LFM2.5-350M`), `LEGACY-PINS.json`, `SOURCE-PINS.json`, and `AUX-PINS.json`.
- **Strict `$0.00` GPU Phase 0 hold (authorized per `dec_0858f6582c249513` Option 1 `v6_3_light_reg`):**
  - `c0.py` and `c0_control.py` are strictly **dry-only** (`paid_execution_enabled: false`, `gpu_hold: true`, `provider_calls: 0`) and unconditionally refuse `--execute`.
  - `c1_v6_3.py` defaults to `--dry-plan` (CPU-safe, `paid_execution_enabled: false`, `gpu_hold: true`, `provider_calls: 0`) and fails closed on `--execute` without explicit Daniel `C1-v6.3` authorization, active Vast credit floor `$8.00` + phase-cap headroom (`>= $8.60` for `$0.60` cap), cap `<= $0.60`, owned label `nyqo-v6.3-*`, guard nonce, and an RTX 4090 GPU.
  - ZERO Vast API calls, ZERO GPU usage, ZERO `vast_gpu` leases, and ZERO blind-bank (`sealed-promotion-bank`) access occur during Phase 0 CPU verification and freeze.
- **Updated budget accounting & Vast credit floor:**
  - Total budget envelope: **`$15.00 USD`**.
  - Cumulative prior spend: **`$3.456 USD`** (`$0.323` `C0` + `$0.994` `C1-v4` + `$0.445` `C1-v5` + `$0.560` `C1-v5.1` + `$0.400` `C1-v6A` + `$0.388` `C1-v6.1` + `$0.346` `C1-v6.2`).
  - Remaining envelope: **`$11.544 USD`**.
  - **Active Vast credit floor (`VAST_CREDIT_FLOOR_USD = 8.00`):** `c0.py:approval()` and `c1_v6_3.py:approval()` fail closed unless `vast_credit_usd >= $8.00 + cap` (`>= $8.60` for `C1-v6.3`).
  - Phase caps:
    - `C1-v6.3 <= $0.60 USD` (`v6_3_light_reg` single-seed SFT screen: Stage 0 B0 + Stage 1 light-regularized SFT saving `50%` `mid`, `75%`, and `final` adapters + Stage 1.5 admission + Stage 3 exposed eval + Stage 4 export parity across adapters; credit-floor-gated after Phase 0 passes)
    - `C2-v6.3 <= $1.50 USD` (strictly unauthorized until `C1-v6.3` gates are reviewed and Daniel explicitly approves)
  - Owned instance label prefix: `nyqo-v6.3-`.

---

## 2. Reference baselines (`OBSERVED-BASELINES-20261108.json`) & controlled `v6.1` / `v6.2` -> `v6.3` design

Verified observed baselines (`OBSERVED-BASELINES-20261108.json`):
- **`B0` (`LiquidAI/LFM2.5-350M`):** `IFEval 201/279` strict (`206` loose), `MBPP+ 45/184`, `tool_call 114/150` (`40/50` abst), `ARC-E 564/1,162`.
- **`N1` (497M reference):** `IFEval 186/279`, `MBPP+ 43/184`, `tool_call 118/150` (`37/50` abst), `ARC-E 613/1,162`.
- **`C1-v6.1-SFT` (`lr=6.0e-5`, `warmup=40`, `beta_kl_b0=0.12`, `wd=0.0`, `||dW||_F=1.9304`):** `ARC-E 595/1,162`, `MBPP+ 41/184` (`184/184` fenced; `44–45` at `0.80x–0.90x` / `||dW||_F=1.54–1.74`), `IFEval 191/279`, `tool_call 117/150` (`43/50` abst), `pool/dev 91.94%` call / `97.08%` schema (`ticket:quoted 100%`, `dispatch_pair 75%/50%`), `pool/val sel 87/120` (`ticket:sel 17.5%`).
- **`C1-v6.2-SFT` (`lr=3.5e-5`, `warmup=213`, `beta_kl_b0=0.20`, `wd=0.05`, `||dW||_F=1.5007`):** clean falsification (`0/7` gates) caused by triple-damping under-training (`ARC-E 581`, `MBPP+ 38` with only `140/184` fenced, `IFEval 183`, `tool_call 111`, `ticket:quoted 0%`, `val/ticket:selection 0%`, `prose_bf16_nll=0.04120` improving monotonically `0.05282 -> 0.04759 -> 0.04120`).

**Controlled single-knob `v6.3` (`v6_3_light_reg`) hypothesis:**
1. **Restore `v6.1`'s exact optimization strength:** **`DEFAULT_SFT_LR = 6.0e-5`** (`40`-step linear warmup, cosine decay to **`6.0e-6`**), **`DEFAULT_BETA_KL_B0 = 0.12`** (exact streamed full-vocab KL to frozen `B0`).
2. **Apply ONE single gentle regularization knob:** **`DEFAULT_SFT_WEIGHT_DECAY = 0.80`** in decoupled AdamW on trainable LoRA `A/B` parameters ONLY.
   - At `lr_peak = 6.0e-5 -> 6.0e-6` over `~4,250` groups (`sum(lr_t) ≈ 0.140`), per-step weight decay at peak LR is `1 - 6e-5 * 0.80 = 0.999952` (`0.0048%`/step, zero under-training), while cumulative shrinkage pulls native `||dW||_F` from `v6.1`'s `1.930` into **`~1.65–1.75`** (matching `v6.1_mid` `1.717` / `v6.1_0.90x` `1.737`).
   - Saving `50%` (`mid`), `75%`, and `final` adapters automatically samples the convergence/norm frontier.
3. **Hold `v6.2`'s clean debiased pool fixed (`nyqo-c0-pool-v6.3`, `SCHEDULE_SEED = 20261211`):**
   - Tests `v6.2`'s `"Ignore"` verb diversification (`ticket` train `"ignore"` `1,100 CALL >= 1,033 ABST`), `memo_filter_pick`, metadata-free `panel_pair`, and `if_prose_bullets_freq` for the first time at full `6.0e-5` convergence strength!

---

## 3. Prospective `nyqo-c0-pool-v6.3` connected-component pool & schedule

- **100% byte-identical held-out `dev` and `val` splits vs `v5.1`, `v6`, `v6.1`, and `v6.2`:**
  - `pool/dev.jsonl`: `14` components × `80` rows = **`1,120` rows**, exact SHA256 **`3a900a3c18342fc703a150e48d75d2187e6498f4e0db92267a3af2ace0bcd6c2`**.
  - `pool/val.jsonl`: `11` components × `80` rows = **`880` rows**, exact SHA256 **`1a1d52ec138cbe9ede37b0caf997a3ff6c5c6d89851438d1ad3bbddb66e89028`**.
- **Total pool counts:** **`108` connected components** (`83` `train`, `14` `dev`, `11` `val`), **`35,200` unique normalized prompts** (`33,200` `train`, `1,120` `dev`, `880` `val`), **`14` pure-AST code ops** (zero inline `assert` in targets), **`0` prior/historical collisions**, **`100%` gold verified by `verifiers.score_row`**.
- **Anti-flooding quota-controlled `schedule.json` (`SCHEDULE_SEED = 20261211`):**
  - `nt >= 760,000`, `total_replay_target = 264,000`, `T >= 1,000,000`, `nr / T >= 0.25`, `replay_if_prose <= 5.0%`, `replay_code >= 11.5%`, `code_fenced >= 55%`, `max_single_code_op <= 22%`, `replay_algo >= 9.0%`, `max_rows_per_replay_op <= 1,600`, `max_short_algo_op_rows <= 850`, `tool_row_share >= 54%`, `short_2tok <= 15%`, `short_3tok <= 15%`.

---

## 4. Unchanged parity & admission thresholds (ZERO relaxation) & 7 `C2-v6.3-SFT` Promotion Gates

- **All 8 ratified `v4` BF16+FP32 `export_checks` thresholds remain 100% unchanged** (`bf16_batch_kl <= 0.015`, `bf16_batch_logit <= 1.0`, `bf16_kl <= 0.005`, `bf16_target_nll <= 0.020`, `bf16_logit <= 1.0`, `fp32_batch <= 1e-4`, `fp32_trunc <= 1e-3`, `fp32_merge <= 1e-4`).
- **7 falsifiable `C2-v6.3-SFT` promotion gates (anchored to `OBSERVED-BASELINES-20261108.json`):**
  1. `ARC-E >= 588 / 1,162` (`>= +24` vs `B0` `564`, exact paired McNemar `p <= 0.01`).
  2. `MBPP+` (local `bwrap` strict) `>= 45 / 184`, `wrong_name <= 36`, `184/184` fenced, `single_return <= 25`.
  3. `IFEval` strict `>= 197 / 279`.
  4. `tool_call` native `>= 118 / 150` (`>= 41 / 50` abstention).
  5. `pool/dev`: `call >= 92%`, `schema >= 97%`, `abst = 100%`, `FC = 0%`, `dev/ticket:dispatch_pair` schema `>= 92%` & call `>= 80%`, `STAGE2-ADMISSION` PASS.
  6. `pool/val` `selection`: `>= 108 / 120` (`>= 90%`), `val/ticket:selection >= 80%` (`>= 32/40`), `schema = 100%`, `abst = 100%`, `FC = 0%`.
  7. Stage 4 Export Parity & Norm: all `8/8` unchanged `v4` gates PASS, `prose_bf16_kl <= 0.005`, `prose_bf16_nll <= 0.020`, native `||dW||_F ∈ [1.50, 1.80]`.
