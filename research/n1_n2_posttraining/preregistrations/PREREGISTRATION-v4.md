# C0 Prerequisites & Batched Recalibration Freeze v4 — 2026-12-03

## Provenance and continuity with immutable v1, v2 & v3

- Frozen v1 (`c0-prerequisites-20261203`, `7bdcc0db...`), frozen v2 (`c0-v2-20261203`, `71a15bd9...`), frozen v3 (`c0-v3-20261203`, `d9d1c915...`), and all 9 legacy local pins remain **completely immutable**.
- Cumulative prior C0 spend across C0-v2 (`$0.080`) + C0-v3 (`$0.056`) is **`$0.136 USD`**, leaving **`$1.364 USD`** inside the already-approved **`$1.50 USD` cumulative C0 cap**.
- C0-v3 verified **`9.19x` batched SFT speedup** (`666.3 target tok/s`, `0.417 h / 1M-token seed`) with `causal-conv1d 1.7.0` active and `deterministic_math_sdp`, then failed closed at RL step 0 on a compounded check comparing right-padded `B=4` batched states against `B=1` truncated prefix (`kl = 0.00706 > 0.005`, while `same_len_future_mut_max_logits = 0.0` passed).
- Daniel approved `PREREGISTRATION-v4` + one final fast **`C0-v4` RTX 4090 calibration** strictly inside the remaining **`$1.364 USD`** headroom (`$1.50` cumulative cap). C1/C2/C3 remain strictly UNAUTHORIZED.

## Frozen pool reuse (byte-identical to v1/v2/v3)

- Reuses the exact materialized, license-pinned (`LicenseRef-Project-Authored-Internal-Use`), connected-component split pool (`pool/SHA256SUMS` = `4ab25fb252f89d21b951e19570df6e8c45cc8bfd1d4438b9ba82b57de9fe1c22`, `1,000,039` exposures, `25.0003%` replay share, `61` split-disjoint components, `28,800` unique normalized prompts, `0` prior-exposure collisions).

## Ratified v4 numerical, parity & transfer contracts

1. **Decoupled RL rollout parity (`rl_group_step`, timed separately in `causal_check_seconds`):**
   - **Exact causal non-leakage:** `same_len_future_mut_max_logits == 0.0` (exact bitwise zero on identical-shape `B=1` future-mutated forward);
   - **Unconfounded `B=1` truncated-prefix BF16 check:** `abs(kl_full_to_prefix) <= 0.005` and `max_logits <= 1.0` (comparing `B=1` full `input_ids+y` vs `B=1` truncated `input_ids+y[:k]`);
   - **Explicit `B=4`-vs-`B=1` BF16 batching check:** `abs(kl_batch_vs_single) <= 0.015` and `batch_max_logits <= 1.0` (comparing right-padded batched `h_det` vs `B=1` full `hf` at identical positions).
2. **Export & batched-vs-unbatched parity (`export_checks`):**
   - BF16 batched-vs-unbatched: `bf16_batch_kl_max <= 0.015`, `bf16_batch_logit_max_abs <= 1.0`;
   - BF16 live-vs-merged: `bf16_kl_max <= 0.005`, `bf16_target_nll_max_abs <= 0.02`, `bf16_logit_max_abs <= 1.0`;
   - Unchanged strict FP32 gates: `fp32_batch_logit_max_abs <= 1e-4`, `fp32_trunc_logit_max_abs <= 1e-3`, `fp32_logit_max_abs <= 1e-4`.
3. **Compressed mirroring & polite concurrent-Vast polling (`c0_control.py`):**
   - `Provider.cli` uses exponential backoff (`15s -> 30s -> 60s`) on HTTP 429; main guard loop polls every `15 s` (`>= 15 s`), heartbeat staleness threshold `45 s`.
   - Artifact transfer uses compressed `tar -czf -` (`artifacts.tar.gz`) with `240 s` timeout.
   - Cumulative C0 cap enforced in code: `prior_c0_spent_usd >= 0.136`, `budget_usd <= 1.364`, `prior + budget <= 1.50`, `stop_spend_upper_usd = 1.05`, `work_stop_seconds = 2400` (40 min), independent owned-only backup watchdog at 50 min.
4. **Phase 1 & Phase 2 fail-closed rule:**
   - Phase 1 CPU prepare + smoke must PASS on `<cpu-verification-host> and release `<local-path> (`LOCK_FREE`) before any GPU rental.
   - Phase 2 completes 100 batched SFT groups, 32/32 batched RL groups (`128` rollouts), 4 `max_new_tokens=256` RL groups, `C0-EVAL-TIMING.json` (batched dev gen + batched ARC + IFEval + native `tool_call` + MBPP+ sandbox capabilities/timing), and CUDA `export_checks` (`C0-RESULT.json`), then tears down ONLY the owned `nyqo-c0-v4-*` contract and stops before C1.
