# Nyqo N1/N2 Post-Training Research Track (`v4`–`v6.3`)

Controlled post-training experiments on `LiquidAI/LFM2.5-350M` (`B0`) targeting tool-use routing, abstention safety, Python code generation (`MBPP+` strict `bwrap`), instruction following (`IFEval`), and reasoning (`ARC-Easy`) under strict preregistered gates, exact full-vocabulary streamed KL regularization, and BF16/FP32 LoRA merge parity checks.

## Layout
- [src/](src/trainer.py): Mixed-precision LoRA (`rank=8`, `alpha=4`), exact full-vocab single/dual-reference streamed KL (`Streamed` / `StreamedDual`), AST-sandboxed code & instruction verifiers ([verifiers.py](src/verifiers.py)), connected-component programmatic pool generator ([pool.py](src/pool.py)), operational Stage-2 RLVR admission checks ([STAGE2-ADMISSION.md](src/STAGE2-ADMISSION.md)), dry-only fail-closed guards ([c0.py](src/c0.py), [c0_control.py](src/c0_control.py)), and unit tests ([test_trainer.py](src/test_trainer.py), [test_control.py](src/test_control.py), [test_c1_v6_3.py](src/test_c1_v6_3.py)).
- [preregistrations/](preregistrations/PREREGISTRATION-v6.3.md): Immutable preregistration specifications from `v4` through `v6.3`.
- [results/CAMPAIGN-SUMMARY.json](results/CAMPAIGN-SUMMARY.json) & [results/C1-V6.3-CLOSEOUT.md](results/C1-V6.3-CLOSEOUT.md): Verified exposed-dev benchmark progression and `C1-v6.3` closeout.

## Exposed-Dev Progression (`B0` vs `497M N1` vs `C1-v6.1` / `v6.2` / `v6.3`)

| Metric | `B0` (350M) | `N1` (497M ref) | `C1-v6.1` (`6e-5`, `kl=0.12`, `wd=0`) | `C1-v6.2` (`3.5e-5`, `kl=0.20`, `wd=0.05`) | `C1-v6.3` (`6e-5`, `kl=0.12`, `wd=0.80`) |
|---|---:|---:|---:|---:|---:|
| `ARC-E` (/1162) | 564 | 613 | **595** | 581 | 585 |
| `MBPP+` `bwrap` (/184) | 45 | 43 | 41 (`184` fenced) | 38 (`140` fenced) | 40 (`184` fenced, `27` `wrong_name`) |
| `IFEval` strict (/279) | 201 | 186 | **191** | 183 | 176 |
| `tool_call` native (/150) | 114 (`40` abst) | 118 (`37` abst) | 117 (`43` abst) | 111 (`44` abst) | **118 (`44` abst)** |
| `pool/dev` call / schema | 0% / 0% | n/a | **91.9% / 97.1%** | 75.6% / 96.1% | 90.0% / **97.4%** |
| `pool/val` `selection` (/120) | 0 | n/a | 87 (`17.5%` ticket) | 80 (`0.0%` ticket) | **119 (`97.5%` ticket)** |
| `||dW||_F` | 0.00 | n/a | 1.9304 | 1.5007 | 1.8673 (`mid 1.6383`, `75% 1.7887`) |
| `prose_bf16` KL / NLL | 0 / 0 | n/a | `0.00613 / 0.03279` | `0.00411 / 0.04120` | **`0.00196` / `0.02251`** |

## Running Unit Tests
```bash
PYTHONPATH=research/n1_n2_posttraining/src python3 -m unittest -v test_trainer test_control
python3 scripts/verify_repository.py
```

## Public-Repository Scope
This branch excludes all binary checkpoints/weights, generated JSONL datasets, credentials, provider logs, host-specific paths, and the sealed promotion bank.
