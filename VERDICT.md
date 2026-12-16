# Verdict: SONAPSE-SUPERMIX-TRANSFER

**Overall Outcome:** **BREAKTHROUGH BAR NOT MET.**  
The project succeeded in its scientific objective: it produced a clean, preregistered, 5-seed evaluation on SHA-256-locked splits and **falsified** the headline claim.

---

## Per-Hypothesis Verdict

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1 (Transfer ≥ 70% OOD, ≥ 80% breakthrough)** | **FALSIFIED** | `recon_transfer` retained 63.3% on `sealed_test_ood_layout` (18.6% vs 29.4% `native_ceiling`) and 65.0% on `sealed_test_ood_class` (9.3% vs 14.3%), below the 70% bar. It did beat `shuffled_adapter` (4.7% / 0.0%). |
| **H2 (Recurrence beats mapper under delay+noise)** | **INCONCLUSIVE / MIXED** | `byte_matched_gru` beat `mapper_expert` on ID (60.2% vs 44.2%) and OOD-layout (33.6% vs 28.5%), but `mapper_expert` dominated OOD-class (42.8% vs 19.4%). |
| **H3 (Reconstruction beats JEPA OOD)** | **SUPPORTED (directionally)** | `recon_transfer` beat `jepa_transfer` on all splits (31.9% vs 27.4% ID; 18.6% vs 16.9% OOD-layout; 9.3% vs 8.0% OOD-class), though by < 5.0 pp OOD. |
| **H4 (Byte Frontier ≤ 64 KB)** | **FALSIFIED** | `byte_matched_gru` (5,292 B) beat `recon_transfer` (5,916 B) on absolute success across every split. |
| **H5 (M01 Delay-Bank Robustness)** | **INCONCLUSIVE** | `recon_transfer_m01` matched `recon_transfer` cleanly (no regression), but did not show a > 5 pp recovery gain on `delay_1` in this setup. |
| **H6 (C99 Deployment & Bit-Parity)** | **UNVERIFIED** | `c99/sonapse_runtime.c` is implemented, but no C99 compiler was available on `PATH` in this environment to compile and run the parity binary. |

## What Would Change the Conclusion
1. Training the frozen head with **higher-capacity teacher-forced / RL fine-tuning** so `native_ceiling` reaches > 85% ID before testing transfer.
2. Using a **non-linear or 2-layer adapter** (within the 200-param budget, e.g., rank-4 bottleneck + residual) if linear alignment between heterogeneous modalities (local patch vs raycast) is structurally under-parameterized.
