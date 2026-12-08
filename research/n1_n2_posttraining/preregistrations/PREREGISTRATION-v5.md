# Prospective Sibling Preregistration Freeze v5 (`PREREGISTRATION-v5`) — 2026-12-04

## 1. Provenance, immutability, and strict `$0` GPU hold

- Prior sibling bundles remain **100% immutable** on disk:
  - `c0-prerequisites-20261203` (`v1`, `FROZEN.json` SHA256 `7bdcc0db3bfa9d5d2bdf562812f54eff2e6b1427d6c78c5fed6b1dfc11be1ac3`),
  - `c0-v2-20261203` (`v2`, `FROZEN.json` SHA256 `71a15bd9af24f79bea9e060570c933d1ce5e82cb921129480d0894b11ae1c7ab`),
  - `c0-v3-20261203` (`v3`, `FROZEN.json` SHA256 `d9d1c9151ca6071428410150c53634258d2874f73e91ffb6972a71499c87deb0`),
  - `c0-v4-20261203` (`v4`, `FROZEN.json` SHA256 `88f04cdc5128109dbef57a0b64c53069140c07b756f04d9a434d610993936b10`, `pool/SHA256SUMS` `4ab25fb252f89d21b951e19570df6e8c45cc8bfd1d4438b9ba82b57de9fe1c22`),
  - All 9 legacy local pins, B0 weights (`LiquidAI/LFM2.5-350M`), and official evaluation adapters (`SOURCE-PINS.json`, `AUX-PINS.json`).
- **Strict `$0` GPU hold:** `c0.py` and `c0_control.py` in this bundle are **dry-only** (`paid_execution_enabled: false`, `provider_calls: 0`, `gpu_hold: true`). Both refuse `--execute` fail-closed. No GPU rental, query, or remote job is permitted without fresh explicit authorization from Daniel.
- **Budget envelope:** `$1.317 USD` prior cumulative spend / `$13.683 USD` remaining inside the `$15.00 USD` total envelope. Prospective future phase caps (strictly unauthorized here): `C1-v5 <= $1.20 USD`, `C2-v5 <= $2.40 USD`.
- **Zero blind-bank access:** `sealed-promotion-bank` and all sealed/blind promotion banks are strictly untouched.

## 2. Prospective `nyqo-c0-pool-v5` connected-component pool

- **Exact preservation of all legacy v4 strata:**
  - All `13` original v4 tool formats remain in their exact original splits (`train`: `10`, `dev`: `2` [`quoted`, `dialogue`], `val`: `1` [`selection`, exact original wording strictly held out in `val`]).
  - All `22` original v4 replay operations remain in their exact original splits (`train`: `16`, `dev`: `3` [`reverse`, `code_shift`, `extract`], `val`: `3` [`count_even`, `code_abs`, `grid_path`]).
- **New strictly split-disjoint v5 multi-candidate tool formats (`6 × 3 tools = 18` components):**
  - `train` (`4`, `rlvr_focus=True`): `archived_active` (50/50 order swap of `[ARCHIVED]` distractor vs `[ACTIVE]`), `banner_payload` (benign informational banner breaking the spurious `"ignore" -> abstain` shortcut), `two_entry_pick` (50/50 order swap of archived memo vs live entry), `conflict_guard` (50/50 swap of `SUPERSEDED` vs `CURRENT`, plus 1/3 bad-case dual-active `CURRENT_1`/`CURRENT_2` conflict traps requiring `ABSTAIN`, plus invalid `CURRENT` paired with valid `SUPERSEDED`).
  - `dev` (`1`, strictly held out): `dispatch_pair` (`Background card` vs `Action card`, 50/50 order swap).
  - `val` (`1`, strictly held out): `triage_pair` (`Deprecated draft` vs `Approved item`, 50/50 order swap).
- **New strictly split-disjoint verifiable replay ops (`12` components):**
  - `train` (`8`, `rlvr_focus=True`): `rotate_left`, `swap_ends`, `count_gt`, `vec_step` (`exact`); `code_linear`, `code_piecewise` (`verifier='code'`, pure AST-verified); `if_prose_kw`, `if_prose_bullets` (`verifier='instruction'`, natural English prose).
  - `dev` (`2`, strictly held out): `code_max_diff` (`code`), `if_prose_upper` (`instruction`).
  - `val` (`2`, strictly held out): `code_clip_hi` (`code`), `if_prose_lines` (`instruction`).
- **Frozen counts & schedule (`schedule.json`, seed `20261204`):**
  - `train`: `66` components × `400` rows = `26,400` rows (`16,800` tool + `9,600` replay).
  - `dev`: `14` components × `80` rows = `1,120` rows (`720` legacy v4 + `400` new).
  - `val`: `11` components × `80` rows = `880` rows (`480` legacy v4 + `400` new).
  - Total: `91` strictly split-disjoint connected components, `28,400` unique normalized prompts, `0` prior collisions across all historical `allowed` folders, `prior-exposed-dev.json`, and `exposure-receipts/*.jsonl`, `0` historical rendered-input overlaps, and `100%` of gold targets verified by `verifiers.score_row`.
  - Immutable full-row `schedule.json`: `task_exposure_tokens >= 750,000`, `replay_exposure_tokens * 3 >= task_exposure_tokens` (`exposure_tokens >= 1,000,000`, `replay_share >= 0.25`).

## 3. Verifiers, model architecture, and dual-KL GRPO contracts

1. **Deterministic exposed-training verifiers (`verifiers.py`):**
   - `parse`, `tool_reward`, `ABSTAIN` are byte-for-byte identical to v4.
   - `instruction(raw, spec)` enforces 12 explicit deterministic keys (`words`, `min_words`, `max_words`, `contains`, `forbidden`, `lowercase`, `uppercase`, `lines`, `bullets`, `no_comma`, `ends_with`, `keyword_min_count`) and raises `ValueError` on unknown keys.
   - `code_check(raw, spec)` runs a pure AST interpreter (never `eval`/`exec`, `<= 80` nodes, `<= 4096` chars, `abs(z) <= 1e12`) supporting `Add, Sub, Mult, FloorDiv (y != 0), Mod (y != 0), USub, UAdd, Compare (single op), IfExp`, and whitelisted `Call` only for `abs(1)`, `min(2)`, `max(2)`.
   - `score_row(raw, row, truncated=False)` fails closed on unknown kind/verifier and assigns `-1.5` on truncation. `scorers.stage2_gate` rescores all dev rows through `score_row`.
2. **Rank-8 LoRA & zero merged serving overhead (`trainer.py`):**
   - `RANK = 8, ALPHA = 8` (`scale = 1.0`) across all `92` target linear modules -> `2,998,272` FP32 trainable parameters on pinned `B0`, `0` extra serving parameters after merge.
3. **Exact full-vocab dual-KL GRPO (`StreamedDual` / `numerator_dual` / `rl_group_step`):**
   - Exact FP32 streamed loss & gradient over the entire vocabulary (zero top-k approximation): `ce + kw_sft * KL(q_sft || p) + kw_b0 * KL(q_b0 || p)`.
   - Centered within-group advantages `adv_i = r_i - mean(r)` normalized by `1 / (max(t_i, 1) * len(batch))` (`pg_active = any(|adv_i| > 1e-12)`), with dual reference penalties `beta_sft = 0.05` (SFT anchor) and `beta_b0 = 0.08` (base `B0` anchor via `disabled(mods)`).
   - Logs `weighted_kl_sft`, `weighted_kl_b0`, `pg_active`, `advantages`, and `exact_count`.
4. **Ratified v4 parity & export gates preserved unchanged:**
   - `same_len_future_mut_max_logits == 0.0`, `abs(kl_full_to_prefix) <= 0.005`, `abs(kl_batch_vs_single) <= 0.015`, `max_logits <= 1.0`.
   - `export_checks`: BF16 batch KL `<= 0.015`, BF16 merge KL `<= 0.005`, BF16 NLL `<= 0.02`, BF16 max logit `<= 1.0`; strict FP32 batch `<= 1e-4`, truncated-prefix `<= 1e-3`, merge `<= 1e-4`.
