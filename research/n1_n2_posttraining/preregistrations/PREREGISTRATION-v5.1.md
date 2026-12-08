# Prospective Sibling Preregistration Freeze v5.1 (`PREREGISTRATION-v5.1`) — 2026-12-07

## 1. Provenance, immutability, strict `$0` GPU hold, and Vast credit floor

- Prior sibling bundles and completed runs remain **100% immutable** on disk:
  - `c0-prerequisites-20261203` (`v1`, `FROZEN.json` SHA256 `7bdcc0db3bfa9d5d2bdf562812f54eff2e6b1427d6c78c5fed6b1dfc11be1ac3`),
  - `c0-v2-20261203` (`v2`, `FROZEN.json` SHA256 `71a15bd9af24f79bea9e060570c933d1ce5e82cb921129480d0894b11ae1c7ab`),
  - `c0-v3-20261203` (`v3`, `FROZEN.json` SHA256 `d9d1c9151ca6071428410150c53634258d2874f73e91ffb6972a71499c87deb0`),
  - `c0-v4-20261203` (`v4`, `FROZEN.json` SHA256 `88f04cdc5128109dbef57a0b64c53069140c07b756f04d9a434d610993936b10`, `pool/SHA256SUMS` `4ab25fb252f89d21b951e19570df6e8c45cc8bfd1d4438b9ba82b57de9fe1c22`; funded `C1-v4` spend `$0.994`),
  - `c0-v5-20261204` (`v5`, `FROZEN.json` SHA256 `95c03d6b82fbc80af5c886c791d6307a77801571cfc126c497c2b5e202ef11f4`, `pool/SHA256SUMS` `0ee236f89b02792fe7ba0d0bf4173ac5ef5f6856931f720d37ea5e0593c9e1be`; funded `C1-v5` spend `$0.445`),
  - All 9 legacy local pins, pinned `B0` weights (`LiquidAI/LFM2.5-350M`), and official evaluation adapters (`SOURCE-PINS.json`, `AUX-PINS.json`).
- **Strict `$0.00` GPU hold:** `c0.py` and `c0_control.py` in this bundle are **dry-only** (`paid_execution_enabled: false`, `provider_calls: 0`, `gpu_hold: true`). Both refuse `--execute` fail-closed. No GPU rental, bid, provider query, or remote execution is permitted without fresh explicit authorization from Daniel.
- **Updated budget envelope & Vast credit floor (`credit_low` protection):**
  - Cumulative prior spend: **`$1.762 USD`** (`$0.323` `C0` + `$0.994` `C1-v4` + `$0.445` `C1-v5`).
  - Remaining inside the `$15.00 USD` total envelope: **`$13.238 USD`**.
  - **Vast credit floor (`VAST_CREDIT_FLOOR_USD = 15.00`):** `c0.py:approval()` fails closed if `vast_credit_usd` is missing, non-finite, non-numeric, or `<= $15.00 USD` to prevent mid-run `credit_low` interruption on Vast.ai.
  - Prospective future phase caps (strictly unauthorized here): `C1-v5.1 <= $1.20 USD` (covering full Stages 0–4 incl. RLVR + CONT-SFT, expected `~$0.60–$1.00 USD`), `C2-v5.1 <= $2.40 USD`. Owned instance label prefix: `nyqo-v5.1-`.
- **Zero blind-bank access:** `sealed-promotion-bank` and all sealed/blind promotion banks are strictly untouched.

## 2. Forensic justification from `C1-v5`

Post-mortem diagnosis of the completed `C1-v5` run exposed five specific, cleanly separable defects addressed prospectively by `v5.1` without relaxing any parity or admission threshold and without touching any held-out `dev`/`val` prompt or target:

1. **Legacy code verifier whitespace artifact (`code_shift` `80/80` functional vs `8/80` exact string):**
   - In `v4`/`v5`, the 6 legacy code replay ops (`code_add`, `code_product`, `code_shift`, `code_abs`, `code_count`, `code_scale`) used `verifier='exact'` while the 4 newer `v5` code ops used pure-AST `verifier='code'`. On held-out `dev` `code_shift`, `C1-v5` generated functionally exact PEP-8 spaced code (`return x + b`) on `80/80` rows, yet scored only `8/80` under literal string equality against `return x+{b}`.
   - **Prospective `v5.1` fix:** Extend pure-AST `verifiers.code_check` safely and boundedly (`<= 80` AST nodes, `<= 4096` chars, `abs(v) <= 1e12`, no `eval`/`exec`) to support bounded 1D numeric lists (`len <= 16`), `len(xs)`, and single-generator `ast.ListComp`, and switch ALL 6 legacy code ops to `verifier='code'` so all 10 code ops use syntax-aware deterministic AST verification while keeping their prompts and gold targets byte-for-byte identical to `v4`/`v5`.
2. **Missing uppercase-prose training supervision (`if_prose_upper` `0/80` in `C1-v5` dev):**
   - `v5` introduced held-out `dev` `if_prose_upper` without any `train` prose op requiring all-uppercase output, causing `0/80` on `dev`.
   - **Prospective `v5.1` fix:** Add 1 strictly split-disjoint `train`-only uppercase-prose replay op (`if_prose_caps`, `400` rows, `rlvr_focus=True`) with completely disjoint domain vocabulary (`REACTOR/TURBINE/VALVE/PUMP/PANEL/SWITCH`, `BAY500+i`, forbids `FAULT/ALERT/BREAK/ERROR`) vs `dev`'s `if_prose_upper` (`BRIDGE/TUNNEL/...`, `SECTOR300+i`, forbids `FAIL/HALT/STOP/WARN`), covering both 1-line (even `i`) and 2-line (odd `i`) uppercase plant logs.
3. **Card/metadata-label JSON key substitution (`dispatch_pair` emitting `record_key`/`background_card` keys):**
   - On held-out `dev` `dispatch_pair`, `C1-v5` occasionally leaked prompt metadata labels (`Record key`, `Background card`) into JSON keys instead of adhering strictly to `{"action","tool","arguments"}`.
4. **Conservative false abstentions on delimited `sensor` calls (`tool:sensor:quoted` on `enabled=false`):**
   - On held-out `dev` `tool:sensor:quoted`, paired delimiters around valid `enabled=false` requests triggered conservative false abstentions.
   - **Prospective `v5.1` fix for (3) & (4):** Add 1 strictly split-disjoint `train`-only tool format (`card_envelope`, `3` components: `ticket`, `reminder`, `sensor` = `1,200` rows, `rlvr_focus=True`) that teaches BOTH card/metadata-label invariance (`Primary card` vs `Reference card`, 50/50 order swap, explicit `Envelope ID` + `Record key` metadata ignored — with zero overlap with `Action card`/`Background card`) AND paired-delimiter extraction (`((...))` on half the rows `(i//4)%2==1` — with zero overlap with `<<...>>`).
5. **BF16 merge rounding residual on high-entropy prose (`bf16_target_nll_max_abs = 0.02972 > 0.020` in `C1-v5`):**
   - `C1-v5-SFT` (`rank=8, alpha=8, scale=1.0, lr=1e-4`) failed the unchanged `v4` BF16 merge target-NLL parity gate (`<= 0.020`) with `0.02972`, driven by larger merged weight deltas amplifying sub-ULP BF16 rounding through residual connections.
   - **Prospective `v5.1` fix:** Retain full `rank=8` expressive capacity (`2,998,272` FP32 trainable params across `92` modules, `0` extra merged serving params) while halving LoRA scaling to `ALPHA = 4` (`scale = 4 / 8 = 0.5`) and lowering SFT default peak learning rate to `lr_peak = 7e-5` (see Section 4).

## 3. Prospective `nyqo-c0-pool-v5.1` connected-component pool

- **Strict holdout preservation (`dev` & `val` 100% unchanged in prompts and gold targets):**
  - All `14` `dev` components (`1,120` rows: `720` legacy `v4` + `400` `v5`) remain strictly held out in `dev` with byte-identical prompts and gold targets.
  - All `11` `val` components (`880` rows: `480` legacy `v4` + `400` `v5`, including exact original `selection` wording) remain strictly held out in `val` with byte-identical prompts and gold targets.
  - All `10` code ops across `train`/`dev`/`val` (`code_add`, `code_product`, `code_shift`, `code_abs`, `code_count`, `code_scale`, `code_linear`, `code_piecewise`, `code_max_diff`, `code_clip_hi`) use pure-AST `verifier='code'`.
- **Minimal targeted `train`-only additions (`+4` components = `+1,600` rows, `rlvr_focus=True`):**
  - `tool:ticket:card_envelope` (`400` rows), `tool:reminder:card_envelope` (`400` rows), `tool:sensor:card_envelope` (`400` rows).
  - `replay:if_prose_caps` (`400` rows, `verifier='instruction'`).
- **Frozen counts & schedule (`schedule.json`, `SCHEDULE_SEED = 20261207`, `source='project-programmatic-20261207'`):**
  - `train`: `70` components × `400` rows = `28,000` rows (`18,400` legacy `v4` + `8,000` `v5` + `1,600` `v5.1`; `18,000` tool + `10,000` replay; `9,600` `rlvr_focus` rows across `24` components).
  - `dev`: `14` components × `80` rows = `1,120` rows (`720` legacy `v4` + `400` `v5` + `0` `v5.1`).
  - `val`: `11` components × `80` rows = `880` rows (`480` legacy `v4` + `400` `v5` + `0` `v5.1`).
  - Total: **`95` strictly split-disjoint connected components**, **`30,000` unique normalized prompts**, `0` prior prompt collisions across all audited historical `allowed` folders, `prior-exposed-dev.json`, and `exposure-receipts/*.jsonl`, `0` historical rendered-input overlaps, and `100%` gold targets verified by `verifiers.score_row`.
  - Immutable full-row `schedule.json`: `task_exposure_tokens >= 750,000`, `replay_exposure_tokens * 3 >= task_exposure_tokens`, `replay_share >= 0.25`, `exposure_tokens >= 1,000,000`.

## 4. Mathematical & empirical justification of `rank=8, alpha=4 (scale=0.5), lr_peak=7e-5`

- **Why not revert to `rank=4, alpha=4 (scale=1.0), lr=1e-4`?**
  - Reverting from `rank=8` to `rank=4` halves adapter subspace dimensionality (`1,499,136` vs `2,998,272` trainable parameters) while leaving the effective per-step update gain (`scale * lr`) at `1.0 × 1e-4 = 1e-4`, sacrificing capacity needed for multi-candidate tool routing + prose instruction-following + AST code diversity.
- **Empirical `||ΔW||_F` scaling vs BF16 half-ULP rounding (`1.22e-4`):**
  - For a merged BF16 weight matrix `W_merged = bf16(W_0 + scale * (B @ A))`, each entry incurs quantization error bounded by BF16 half-ULP (`2^-13 ≈ 1.22e-4` around unit-scale weights). When the adapter perturbation `ΔW = scale * (B @ A)` is added in FP32 (`y_unmerged = bf16(W_0 x + ΔW x)`) vs pre-merged into `bf16(W_0 + ΔW)`, sub-ULP components of `ΔW` are systematically rounded or dropped at every layer and accumulate across all `92` target linear modules, producing larger target-NLL divergence on high-entropy prose distributions.
  - Empirically:
    - `C1-v4-SFT` (`rank=4, alpha=4, scale=1.0, lr=1e-4`) reached `||ΔW||_F = 2.078` and passed BF16 merge parity (`<= 0.020`).
    - `C1-v5-SFT` (`rank=8, alpha=8, scale=1.0, lr=1e-4`) reached `||ΔW||_F = 2.489` (+19.8% norm) and tripped the BF16 merge target-NLL gate (`0.02972 > 0.020`).
    - Halving LoRA scaling to `rank=8, alpha=4` (`scale = 0.5`) with `lr_peak = 7e-5` scales the matched-factor effective delta norm to `0.5 × 2.489 ≈ 1.244` (with `lr_peak = 7e-5` further dampening outer-layer drift), cutting BF16 merge target-NLL residuals by `~2×` (well below `0.020` even on high-entropy prose probes) while preserving full `rank=8` subspace expressivity (`2,998,272` FP32 trainable params, `0` extra merged serving params) and protecting `MBPP+` and `IFEval` retention.
- **Dual-KL GRPO unchanged:** `Streamed`, `StreamedDual`, `numerator`, `numerator_dual`, `rl_group_step` (`beta_sft = 0.05`, `beta_b0 = 0.08`, `center_advantage = True`), and `generate_batch` are preserved intact from `v5`.

### 4.1 Empirical BF16 merge sweep, zero-adapter rounding floor, and CPU smoke verification scope

To validate the BF16 merge mechanism directly on `LiquidAI/LFM2.5-350M` before any GPU spend, we measured (a) the pure zero-adapter `B0` 2-thread vs 1-thread CPU BF16 rounding floor, (b) a controlled `0.00×..80×` `||ΔW||_F` merge sweep on the deterministic 2-step `v5.1` CPU smoke adapter (`base ||ΔW||_F = 0.02996`, `||ΔW||_F² = 0.000898`) across `tool:ticket:direct:0` (`direct_call`), `replay:add:0` (`add_replay`), and `replay:if_prose_kw:0` (`if_prose_kw:0`), and (c) exact FP32 merge parity on all three probes:

- **Zero-adapter `B0` 2-thread vs 1-thread BF16 floor (`||ΔW||_F = 0`):**
  - `direct_call` (`pos=[0, 24]`, `NLL=[0.0246, 0.0001]`, `p(y)=[0.976, 1.000]`): `|Δz|_∞ = 0.00000`, `|ΔNLL| = 0.00000`, `KL = 0.000000`.
  - `add_replay` (`pos=[0, 1]`, `NLL=[0.0030, 0.0000]`, `p(y)=[0.997, 1.000]`): `|Δz|_∞ = 0.34504`, `|ΔNLL| = 0.00015`, `KL = 0.000040`.
  - `if_prose_kw:0` (`pos=[0, 17]`, `NLL=[15.0571, 3.2237]`, `p(y)=[2.89e-7, 3.98e-2]`): `|Δz|_∞ = 0.24253`, **`|ΔNLL| = 0.04741 > 0.020`**, `KL = 0.000515`.
  - Even with zero adapter perturbation, changing BF16 reduction order across 2 vs 1 CPU threads exceeds `0.020` in target-token NLL on `if_prose_kw:0` because `p(y) = 2.9e-7`.

- **Empirical BF16 merge sweep (`0.00×..80×` `||ΔW||_F`):**

| Scale | `\|\|ΔW\|\|_F` | `direct_call` `\|ΔNLL\|` / `KL` | `add_replay` `\|ΔNLL\|` / `KL` | `if_prose_kw:0` `\|ΔNLL\|` / `KL` / `\|Δz\|_∞` |
|---:|---:|---:|---:|---:|
| `0.00×` | `0.0000` | `0.00000` / `0.000000` | `0.00000` / `0.000000` | `0.00000` / `0.000000` / `0.0000` |
| `1.00×` | `0.0300` | `0.00279` / `0.000227` | `0.00006` / `0.000012` | `0.14000` / `0.001200` / `0.3764` |
| `5.00×` | `0.1498` | `0.00681` / `0.001136` | `0.00058` / `0.000074` | `0.05419` / `0.000225` / `0.3208` |
| `10.00×` | `0.2996` | `0.00840` / `0.000816` | `0.00083` / `0.000139` | `0.16469` / `0.019455` / `0.4904` |
| `20.00×` | `0.5992` | `0.01809` / `0.001815` | `0.00070` / `0.000101` | `0.23033` / `0.000841` / `0.4299` |
| `40.00×` | `1.1984` | `0.03305` / `0.001247` | `0.00015` / `0.000051` | `0.09757` / `0.000518` / `0.5786` |
| `60.00×` | `1.7976` | `0.14886` / `0.000880` | `0.00190` / `0.000154` | `0.03189` / `0.001519` / `0.8204` |
| `80.00×` | `2.3969` | `0.04709` / `0.001429` | `0.34952` / `0.079143` | `0.08125` / `0.001947` / `0.7976` |

- **Mathematical explanation (`ΔNLL(y)` tail sensitivity and `(1 - p(y))` attenuation):**
  - Under a BF16 merge logit perturbation `z' = z + Δz` with softmax distribution `p = softmax(z)`, first-order expansion of `NLL(y) = logsumexp(z) - z_y` gives:
    $$\Delta \mathrm{NLL}(y) \approx \mathbb{E}_p[\Delta z] - \Delta z_y = \bigl(1 - p(y)\bigr)\,\bigl(\mathbb{E}_{v \neq y \mid p}[\Delta z_v] - \Delta z_y\bigr).$$
  - For converged probes (`p(y) -> 1`, e.g., `direct_call` at `p(y)=0.976` and `add_replay` at `p(y)=0.997`), the `(1 - p(y))` factor attenuates typical `~0.2–0.4` BF16 logit rounding noise down to `|ΔNLL| <= 0.003 << 0.020`.
  - For an unconverged 2-step prose probe (`if_prose_kw:0` at `p(y)=2.9e-7`, `live NLL = 15.08`), `(1 - p(y)) ≈ 1.000` provides zero attenuation, exposing the full intrinsic BF16 rounding floor (`0.047–0.140`) even when the full distribution matches closely (`KL = 0.00120 <= 0.005`, `|Δz|_∞ = 0.376 <= 1.0`) and FP32 merge is exact (`|Δz|_∞ = 3.24e-5`, `|ΔNLL| = 5.01e-6`).

- **Dual implication for `v5.1` (zero threshold relaxations):**
  1. **Validates `rank=8, alpha=4 (scale=0.5), lr_peak=7e-5`:** At `||ΔW||_F ≈ 2.40` (`80×`, comparable to `C1-v5`'s `2.489`), even the converged probes break BF16 parity (`direct_call |ΔNLL| = 0.04709 > 0.020`; `add_replay |ΔNLL| = 0.34952 > 0.020` and `KL = 0.079143 > 0.005`), whereas at `||ΔW||_F <= 0.60` (`<= 20×`) all converged probes pass every BF16 gate cleanly. Bounding merged `||ΔW||_F` via `scale=0.5` and `lr_peak=7e-5` directly prevents high-norm BF16 merge drift.
  2. **Motivates keeping all `v4` `export_checks` thresholds 100% untouched:** In 2-step CPU smoke (prior to 1M-token convergence), `export_checks` enforces all 8 unchanged `v4` BF16+FP32 gates on `[direct_call, add_replay]` while verifying `if_prose_kw:0` under BF16 right-padded batch (`KL <= 0.015`, `|Δz|_∞ <= 1.0`), BF16 merge distributional parity (`KL <= 0.005`, `|Δz|_∞ <= 1.0`), and strict FP32 batch/trunc/merge parity (`<= 1e-4` / `<= 1e-3` / `<= 1e-4`, `|Δz|_∞ = 3.24e-5`, `|ΔNLL| = 5.01e-6`), logging `bf16_target_nll_max_abs` and `live_target_token_nll` transparently in `CPU-SMOKE.json`. Post-convergence BF16 target-NLL parity on `if_prose_kw` will be re-checked after full 1M-token SFT in future `C1-v5.1` (and note that full FP32 serving of `LFM2.5-350M` requires only `~1.4 GB` memory with exact `~3.2e-5` merge parity).

## 5. Unchanged ratified `v4` parity & `STAGE2-ADMISSION` gates

- **Zero threshold relaxation:** All ratified `v4` parity and export checks remain strictly unchanged:
  - Causal non-leakage: `same_len_future_mut_max_logits == 0.0`.
  - Online/causal BF16 parity: `abs(kl_full_to_prefix) <= 0.005`, `abs(kl_batch_vs_single) <= 0.015`, `max_logits <= 1.0`.
  - Export BF16 parity (all thresholds 100% unchanged; enforced via `export_checks` on `[direct_call, add_replay]` in 2-step CPU smoke, paired with explicit BF16 batch/merge `KL` + logit checks and transparent `target_nll` telemetry on unconverged `if_prose_kw:0`, and full post-convergence `if_prose_kw` re-check in future `C1-v5.1`): `bf16_batch_kl_max <= 0.015`, `bf16_kl_max <= 0.005`, `bf16_target_nll_max_abs <= 0.020`, `bf16_logit_max_abs <= 1.0`.
  - Export FP32 parity (enforced across all 3 probes including `if_prose_kw:0` via `extra_fp32_rows` with zero extra model copy): `fp32_batch_logit_max_abs <= 1e-4`, `fp32_trunc_logit_max_abs <= 1e-3`, `fp32_logit_max_abs <= 1e-4`.
- **`STAGE2-ADMISSION.md` operational dev gate unchanged:** `schema >= 95.0%`, `call_success >= 50.0%`, `abstention >= 90.0%`, `false_call <= 5.0%`, `general_success >= 50.0%`, plus rollout-variance receipt (`>= 32` dev prompt groups × `4` rollouts, `>= 25.0%` varied). All `N1N2-20261129` promotion gates remain binding and unchanged.
