# SONAPSE-SUPERMIX-TRANSFER

**A decisive, preregistered test of frozen-head transfer at kilobyte scale (≤ 64 KB).**

> [!IMPORTANT]
> **Negative-Results & Verdict First:** The breakthrough bar (H1 ≥ 80% OOD retention + H4 byte-frontier dominance + H6 verified C99 deployment) was **NOT MET**. See [VERDICT.md](VERDICT.md) and the Negative-Results Ledger below. Every headline number sits beside its winning control.

---

## 1. Sealed Test Results (5 Seeds, Clean Regime)

| Arm | Total Bytes | `sealed_test_id` | `sealed_test_ood_layout` | `sealed_test_ood_class` |
|-----|------------:|-----------------:|-------------------------:|------------------------:|
| `random_walk` (floor) | 580 B | 10.1% | 8.0% | 10.6% |
| `shuffled_adapter` (floor) | 5,916 B | 10.1% | 4.7% | 0.0% |
| `reset_state` (memoryless) | 5,292 B | 16.5% | 6.8% | 0.9% |
| `mapper_expert` (algorithmic) | 580 B | 44.2% | 28.5% | **42.8%** |
| `byte_matched_gru` (conventional) | 5,292 B | **60.2%** | **33.6%** | 19.4% |
| `native_ceiling` (same-encoder) | 5,292 B | 48.4% | 29.4% | 14.3% |
| `recon_transfer` (candidate, 156-param adapter) | 5,916 B | 31.9% (65.9% ret.) | 18.6% (63.3% ret.) | 9.3% (65.0% ret.) |
| `jepa_transfer` (invariance control) | 5,916 B | 27.4% | 16.9% | 8.0% |
| `recon_transfer_m01` (delay-bank) | 6,108 B | 31.9% | 18.6% | 9.3% |

---

## 2. Negative-Results Ledger (Preserved in Full)

1. **H1 (Transfer) FALSIFIED:** `recon_transfer` retained **65.9%** ID, **63.3%** OOD-layout, and **65.0%** OOD-class of `native_ceiling` — all below the preregistered **70%** minimum bar (and well below the **80%** breakthrough bar).
2. **H4 (Byte Frontier) FALSIFIED:** `byte_matched_gru` (5,292 B) outperformed `recon_transfer` (5,916 B) on every split (`60.2%` vs `31.9%` ID, `33.6%` vs `18.6%` OOD-layout, `19.4%` vs `9.3%` OOD-class).
3. **Unseen-Class Generalization:** On `sealed_test_ood_class` (Class 3), `mapper_expert` (**42.8%**) crushed all learned models (`byte_matched_gru` 19.4%, `native_ceiling` 14.3%, `recon_transfer` 9.3%).
4. **C99 Compiler:** `c99/sonapse_runtime.c` is written with zero dependencies, but no C99 compiler (`gcc`/`clang`) was present on `PATH` in this environment, so binary compilation and runtime bit-parity execution remain unverified here.

---

## 3. Replication (CPU-Only, < 15 Minutes)

```powershell
.\replicate.ps1
```

- Preregistration: [PREREGISTRATION.md](PREREGISTRATION.md)
- Byte Accounting: [BYTE_ACCOUNTING.md](BYTE_ACCOUNTING.md)
- Machine-readable results: [results/sealed_results_registry.json](results/sealed_results_registry.json)
