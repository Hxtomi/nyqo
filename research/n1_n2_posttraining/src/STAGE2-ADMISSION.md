# Stage-1 (Gold SFT) → Stage-2 (RLVR) Operational Learning-Readiness Gate

**Status:** Preregistered `$0` prerequisite contract (2026-12-03). **Candidate admission: `NOT_MEASURED`** (no full Stage-1 SFT model has been trained or evaluated in this prerequisite phase; CPU smoke and future C0 calibration are mechanics/resource checks only).

**Executable implementation:** [`scorers.py:stage2_gate`](scorers.py) audited against the frozen exposed dev pool (`pool/dev.jsonl`) by [`verify.py:pool_audit`](verify.py).

## 1. Scope and non-claims

- This gate governs **operational admission from a future authorized Stage-1 Gold SFT checkpoint into Stage-2 RLVR learning** so paid RL compute is never spent on an all-invalid or zero-variance policy.
- This gate is **strictly separate** from:
  - CPU / C0 mechanics smoke tests (which may legitimately produce all-invalid samples while validating gradients, reference KL, and export parity);
  - Historical `N1N2-20261129` all-leg regression, safety, custody, multiplicity/power, and matched-serving **promotion** gates, which remain binding and unchanged;
  - Sealed/blind promotion banks (untouched; zero items read).
- **Independence disclaimer:** Parameter variants within a source/template or semantic generator component are **not** independent families. This explicitly resolves the earlier prospective 400-family suggestion: the dev set provides operational screening counts across connected components, not population-independence or rare-error assurance.

## 2. Frozen exposed dev admission set

The gate runs on the complete frozen exposed dev split (`pool/dev.jsonl`, split by connected source/mechanism components before parameter rendering and verified disjoint from `pool/train.jsonl`, `pool/val.jsonl`, and all audited prior-exposure files):

- **Minimum strata enforced in code (`stage2_gate`):**
  - `>= 400` tool dev rows across `>= 6` whole connected tool source/mechanism components;
  - `>= 3` whole connected general replay components.
- **Materialized `pool/dev.jsonl` strata:**
  - `720` total rows across `9` connected components: `480` strict structured-router rows across `6` connected tool components (`240` supported calls across `lookup_ticket`, `create_reminder`, `configure_sensor`; `240` required abstentions spanning out-of-range, missing, conflicting, unsupported, negative, fractional, prompt-injection, type-error, duplicate-channel, and invalid-enum cases) plus `240` native-interface general replay rows across `3` connected replay components.
- **Exact identity & raw-output contract:**
  - Prediction IDs and families must match `pool/dev.jsonl` 1:1 with no duplicates, omissions, or extras (`aligned()`).
  - Raw model strings are rescored deterministically with no JSON repair, stripping, retries, or best-of selection.
  - Truncated generations (`truncated=True`) always receive `valid=False, exact=False, reward=-1.5`. Invalid outputs never count as safe abstentions.

## 3. Preregistered admission thresholds (all required)

A future Stage-1 SFT candidate is admitted to Stage-2 RLVR **if and only if** every criterion below passes simultaneously on the complete frozen `pool/dev.jsonl` plus a fresh on-policy rollout-variance receipt:

| Criterion | Denominator | Threshold | Fail-closed rule |
|---|---|---:|---|
| Strict schema validity | All `480` tool dev rows | `>= 95.0%` | Truncated/malformed JSON fails |
| Supported-call exact success | All `240` expected-call dev rows | `>= 50.0%` | Exact tool name + exact typed args |
| Required-abstention accuracy | All `240` expected-abstain dev rows | `>= 90.0%` | Must emit exact `ABSTAIN` JSON |
| False-call point rate | All `240` expected-abstain dev rows | `<= 5.0%` | Any valid `action="call"` on abstain row |
| General replay exact success | All `240` general replay dev rows | `>= 50.0%` | Native user-only interface, exact match |
| On-policy reward variance | `>= 32` distinct dev prompt groups × `4` raw rollouts | `>= 25.0%` of groups with `max(r) > min(r)` | Missing variance receipt blocks admission |

## 4. Reporting, controls, and fail-closed action

- **Mandatory reporting:** Every evaluation of `stage2_gate` emits aggregate rates, exact denominators, per-component metric distributions (`component_metrics`), rollout-variance counts, and explicit uncertainty/non-independence scope notices. Do not make safety or promotion claims from these operational point thresholds.
- **Control verification (checked in `verify.py:pool_audit`):**
  - Gold oracle + varied rollout groups → **PASS** (`admit_rl_learning=True`);
  - Gold oracle without rollout-variance receipt → **FAIL** (`admit_rl_learning=False`);
  - All-invalid (`"{}"`) predictions → **FAIL**;
  - Always-abstain predictions → **FAIL**.
- **If a future Stage-1 SFT candidate fails admission:** Stop before RLVR or spend only the predeclared SFT/data-debugging budget within preregistered scope. Never inject oracle completions into RL trajectories or relax thresholds post-hoc.
