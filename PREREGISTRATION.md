# Preregistration: SONAPSE-SUPERMIX-TRANSFER

**Status:** FROZEN BEFORE ANY TRAINING OR SEALED-TEST EVALUATION  
**Date:** 2026-12-16  
**Seeds:** `[101, 202, 303, 404, 505]` (5 independent seeds)  
**Confidence Interval Method:** Paired bootstrap (10,000 resamples, 95% CI) across seeds/episodes.

---

## 1. Claim Under Test

> A frozen policy/readout head, trained against one encoder, can be reused with a **different, independently trained encoder** through a **tiny linear adapter (≤ 200 parameters)**, retaining **≥ 70% of native performance on held-out distribution shift** (unseen layouts and unseen classes), at a **total system size ≤ 64 KB** (weights + adapter + state + runtime accounting), **beating size-matched conventional baselines and algorithmic controls** — and the whole result ships as a **zero-dependency C99 package with bit-parity verification** so anyone can replicate it in minutes on a CPU.

Breakthrough bar: **≥ 80% retention** on H1, plus H4 and H6 passing.

---

## 2. Task Family & Splits

### 2.1 Delayed-Cue Navigation with Corrupted Sensing
- **Grid:** 9×9 bounded grid with walls/obstacles, agent start, and 4 goal/cue classes (`0, 1, 2, 3`).
- **Delayed-Cue Structure:**
  - Step `t = 0`: Goal cue (class `c ∈ {0, 1, 2, 3}`) is visible in the observation.
  - Steps `t = 1 .. D`: Cue is **occluded** (replaced by neutral/zeroed cue channel). Delay `D ∈ {3, 5, 7}` steps.
  - The agent must navigate to the target location corresponding to class `c` within `max_steps = 24`.
- **Two Modalities (Cross-Encoder Split):**
  - **Modality 1 (Grid-Egocentric):** Local 5×5 egocentric patch (walls, open, goal-hint at `t=0`) + proprioceptive `(dx, dy)` + cue one-hot at `t=0`.
  - **Modality 2 (Symbolic-Distance):** Raycast distances (N, S, E, W, NE, NW, SE, SW) + wall-density + cue embedding at `t=0` (different input dimension and encoding).
- **Layout Families:**
  - **Family A (Open + sparse pillars):** Used for Train / Cal / Val.
  - **Family B (Two-room divider with doorway):** Used for Train / Cal / Val.
  - **Family C (Corridor / L-bend):** Used for Train / Cal / Val.
  - **Family D (Four-quadrant maze with offset gates):** **HELD-OUT OOD** — never seen in training, calibration, or validation.
- **Unseen Classes:**
  - Classes `{0, 1, 2}` are seen during training and calibration.
  - Class `3` is **HELD-OUT** from all training and calibration; evaluated only in OOD unseen-class tests (mapped via known class-prototype / relative geometry or tested for zero-shot / few-shot retention).
- **Corruption Regimes:**
  1. `clean`: No sensor noise, 0-step lag.
  2. `noise_5`: 5% bit/feature flip/corruption on sensor channels.
  3. `noise_10`: 10% bit/feature flip/corruption on sensor channels.
  4. `inverted_col`: One sensor column sign-inverted.
  5. `delay_1`: 1-step sensory delay (observation at `t` is from `t-1`).

### 2.2 Splits & Manifests
- `train_enc1`: 2,000 episodes (Families A–C, Classes 0–2, Modality 1)
- `train_enc2`: 2,000 episodes (Families A–C, Classes 0–2, Modality 2, **disjoint** from `train_enc1`)
- `calibration`: 256 episodes (Families A–C, Classes 0–2, paired Modality 1 & 2)
- `validation`: 512 episodes (Families A–C, Classes 0–2)
- `sealed_test_id`: 512 episodes (Families A–C, Classes 0–2) — **SHA-256 hashed, opened once at Phase 4**
- `sealed_test_ood_layout`: 512 episodes (Family D, Classes 0–2) — **SHA-256 hashed, opened once at Phase 4**
- `sealed_test_ood_class`: 512 episodes (Families A–C, Class 3) — **SHA-256 hashed, opened once at Phase 4**

---

## 3. Mandatory Arms

1. **Mapper/Reactive Expert (`mapper_expert`)**: Strongest algorithmic control (BFS/shortest-path on visible/remembered grid without learned weights).
2. **Reset-State Control (`reset_state`)**: Memoryless version of the learned policy (hidden state zeroed every step).
3. **Random Walk (`random_walk`)**: Uniform random action floor.
4. **Shuffled-Calibration Adapter (`shuffled_adapter`)**: Candidate frozen head + adapter fit on randomly permuted calibration pairs (must fail).
5. **Byte-Matched Conventional Baseline (`byte_matched_gru`)**: Standard GRU+MLP distilled/trained and INT4-quantised to the exact same total byte budget (≤ 64 KB).
6. **Native Ceiling (`native_ceiling`)**: Frozen head trained and tested on Encoder 1 (upper bound for retention).
7. **Jointly Trained Ceiling (`joint_ceiling`)**: Encoder 2 + head trained end-to-end together.
8. **Candidate: Reconstruction-Encoder Transfer (`recon_transfer`)**: Frozen head (from Encoder 1) + rarity-weighted linear adapter (≤ 200 params, `d_lat=12` → `12×12 + 12 = 156` params) onto independently trained Reconstruction Encoder 2.
9. **JEPA-Transfer Control (`jepa_transfer`)**: Same protocol with an invariance/JEPA-trained Encoder 2. Expected to underperform OOD.
10. **Robustness Arm (`recon_transfer_m01`)**: Candidate + M01-style ego-consensus with delay bank (`lag ∈ {0, 1, 2}`).

---

## 4. Preregistered Hypotheses & Falsification Conditions

| ID | Hypothesis | Primary Metric | Secondary Metrics | Falsification Condition |
|----|-----------|----------------|-------------------|-------------------------|
| **H1 (Transfer)** | `recon_transfer` retains ≥ 70% of `native_ceiling` on `sealed_test_ood_layout` AND `sealed_test_ood_class` across ≥ 5 seeds, 95% CI excluding `shuffled_adapter`. (Breakthrough: ≥ 80%) | Retention % (`recon_transfer / native_ceiling`) | Absolute success rate, 95% paired bootstrap CI | Retention < 70% on either OOD split, OR 95% CI overlaps `shuffled_adapter`. |
| **H2 (Recurrence)** | Learned recurrent arms (`native_ceiling`, `recon_transfer`) beat `mapper_expert` under delayed-cue + noise conditions. | Success rate on `noise_5` + `noise_10` | Clean success rate, `reset_state` gap | `mapper_expert` ≥ learned arms across delayed-cue + noise regimes. |
| **H3 (Objective)** | `recon_transfer` beats `jepa_transfer` on OOD splits by ≥ 5.0 pp. | OOD success delta (`recon - jepa`) | ID CKA / RSA / R@1 (diagnostics only) | `jepa_transfer` ≥ `recon_transfer` - 5.0 pp on OOD. |
| **H4 (Byte Frontier)** | `recon_transfer` Pareto-dominates `byte_matched_gru` on absolute OOD success at ≤ 64 KB total system bytes. | Absolute OOD success at ≤ 64 KB | Full-system byte breakdown | `byte_matched_gru` ≥ `recon_transfer` at equal/fewer bytes, OR total bytes > 64 KB. |
| **H5 (Robustness)** | `recon_transfer_m01` recovers `delay_1` to within 5.0 pp of `clean` without regressing `clean` (> 2.0 pp drop). | `delay_1` vs `clean` pp gap | `noise_5`, `noise_10`, `inverted_col` | `delay_1` gap > 5.0 pp OR `clean` drops > 2.0 pp. |
| **H6 (Deployment)** | Zero-dependency C99 runtime reproduces Python INT4/FP32 actions at 100% action parity (`max |Δlogit| ≤ 1e-5`) and peak RSS ≤ 4 MB. | Action parity % & `max |Δlogit|` | Peak RSS (bytes), CPU latency | Action parity < 100% OR `max |Δlogit| > 1e-5` OR RSS > 4 MB. |
