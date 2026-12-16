"""Training, calibration, and evaluation pipeline for SONAPSE-SUPERMIX-TRANSFER."""
import json
from pathlib import Path
import numpy as np
from task_env import observe, step_env
from eval_utils import load_split, evaluate_policy, paired_bootstrap_ci, REGIMES, SEEDS
from controls import RandomWalkPolicy, MapperExpertPolicy
from models import Encoder, RecurrentHead, LinearAdapter, PolicyWrapper, bfs_next_action, quantize_int4

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def collect_trajectories(episodes: list, modality: int, max_steps: int = 24) -> list:
    trajs = []
    for ep in episodes:
        grid = np.array(ep["grid"], dtype=np.int32)
        pos = tuple(ep["start"])
        goal = tuple(ep["goal"])
        delay = ep["delay"]
        obs_seq, act_seq = [], []
        for t in range(max_steps):
            obs = observe(grid, pos, goal, t, delay, modality)
            act = bfs_next_action(grid, pos, goal)
            obs_seq.append(obs)
            act_seq.append(act)
            pos = step_env(grid, pos, act)
            if pos == goal:
                break
        trajs.append((np.array(obs_seq, dtype=np.float32), np.array(act_seq, dtype=np.int64)))
    return trajs


def train_encoder_recon(trajs: list, seed: int, epochs: int = 25, lr: float = 0.01) -> Encoder:
    enc = Encoder(seed=seed)
    X = np.vstack([o for o, _ in trajs])
    rng = np.random.default_rng(seed)
    bs = 256
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            xb = X[perm[i:i+bs]]
            z, h = enc.forward(xb)
            x_hat = enc.decode(z)
            err = (x_hat - xb) * (2.0 / len(xb))
            # Backprop
            dWd = z.T @ err
            dbd = err.sum(axis=0)
            dz = (err @ enc.Wd.T) * (1.0 - z ** 2)
            dW2 = h.T @ dz
            db2 = dz.sum(axis=0)
            dh = (dz @ enc.W2.T) * (1.0 - h ** 2)
            dW1 = xb.T @ dh
            db1 = dh.sum(axis=0)
            for p, g in [(enc.Wd, dWd), (enc.bd, dbd), (enc.W2, dW2), (enc.b2, db2), (enc.W1, dW1), (enc.b1, db1)]:
                p -= lr * np.clip(g, -1.0, 1.0)
    return enc


def train_encoder_jepa(trajs: list, seed: int, epochs: int = 25, lr: float = 0.01) -> Encoder:
    """Invariance/JEPA encoder: predicts next-step latent without reconstruction."""
    enc = Encoder(seed=seed)
    rng = np.random.default_rng(seed)
    Wp = (rng.standard_normal((12, 12)) * 0.1).astype(np.float32)
    X_t = np.vstack([o[:-1] for o, _ in trajs if len(o) > 1])
    X_tp1 = np.vstack([o[1:] for o, _ in trajs if len(o) > 1])
    bs = 256
    for _ in range(epochs):
        perm = rng.permutation(len(X_t))
        for i in range(0, len(X_t), bs):
            idx = perm[i:i+bs]
            xb, xb_next = X_t[idx], X_tp1[idx]
            z, h = enc.forward(xb)
            z_next, _ = enc.forward(xb_next)
            z_pred = z @ Wp
            err = (z_pred - z_next) * (2.0 / len(xb))
            dWp = z.T @ err
            dz = (err @ Wp.T) * (1.0 - z ** 2)
            dW2 = h.T @ dz
            db2 = dz.sum(axis=0)
            dh = (dz @ enc.W2.T) * (1.0 - h ** 2)
            dW1 = xb.T @ dh
            db1 = dh.sum(axis=0)
            Wp -= lr * np.clip(dWp, -1.0, 1.0)
            for p, g in [(enc.W2, dW2), (enc.b2, db2), (enc.W1, dW1), (enc.b1, db1)]:
                p -= lr * np.clip(g, -1.0, 1.0)
    return enc


def train_head_bptt(enc: Encoder, trajs: list, seed: int, epochs: int = 20, lr: float = 0.015,
                    joint: bool = False) -> RecurrentHead:
    head = RecurrentHead(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(trajs))
        for idx in perm[:600]:
            obs_seq, act_seq = trajs[idx]
            T = len(obs_seq)
            hs = [np.zeros((1, head.hid_dim), dtype=np.float32)]
            zs, h_encs, logits_list = [], [], []
            for t in range(T):
                z, h_e = enc.forward(obs_seq[t:t+1])
                logits, h_new = head.step(z, hs[-1])
                zs.append(z)
                h_encs.append(h_e)
                hs.append(h_new)
                logits_list.append(logits)
            # BPTT
            dWz = np.zeros_like(head.Wz)
            dWh = np.zeros_like(head.Wh)
            dbh = np.zeros_like(head.bh)
            dWo = np.zeros_like(head.Wo)
            dbo = np.zeros_like(head.bo)
            dh_next = np.zeros((1, head.hid_dim), dtype=np.float32)
            for t in reversed(range(T)):
                lg = logits_list[t]
                exps = np.exp(lg - np.max(lg))
                probs = exps / np.sum(exps)
                dlogits = probs.copy()
                dlogits[0, act_seq[t]] -= 1.0
                dWo += hs[t+1].T @ dlogits
                dbo += dlogits[0]
                dh = (dlogits @ head.Wo.T + dh_next) * (1.0 - hs[t+1] ** 2)
                dWz += zs[t].T @ dh
                dWh += hs[t].T @ dh
                dbh += dh[0]
                dh_next = dh @ head.Wh.T
                if joint:
                    dz = (dh @ head.Wz.T) * (1.0 - zs[t] ** 2)
                    enc.W2 -= lr * 0.2 * np.clip(h_encs[t].T @ dz, -1.0, 1.0)
                    enc.b2 -= lr * 0.2 * np.clip(dz[0], -1.0, 1.0)
            for p, g in [(head.Wz, dWz), (head.Wh, dWh), (head.bh, dbh), (head.Wo, dWo), (head.bo, dbo)]:
                p -= lr * np.clip(g, -1.0, 1.0)
    return head


def fit_transfer_adapter(enc1: Encoder, enc2: Encoder, cal_eps: list, shuffled: bool = False, seed: int = 0) -> LinearAdapter:
    trajs1 = collect_trajectories(cal_eps, modality=1)
    trajs2 = collect_trajectories(cal_eps, modality=2)
    z1_list, z2_list, w_list = [], [], []
    for (o1, _), (o2, _) in zip(trajs1, trajs2):
        z1, _ = enc1.forward(o1)
        z2, _ = enc2.forward(o2)
        # Rarity weighting: t=0 cue-active states get 4x weight
        weights = np.ones(len(o1), dtype=np.float32)
        weights[0] = 4.0
        z1_list.append(z1)
        z2_list.append(z2)
        w_list.append(weights)
    Z1 = np.vstack(z1_list)
    Z2 = np.vstack(z2_list)
    W = np.concatenate(w_list)
    if shuffled:
        rng = np.random.default_rng(seed)
        Z2 = Z2[rng.permutation(len(Z2))]
    adapter = LinearAdapter(lat_dim=12)
    adapter.fit(Z2, Z1, weights=W, reg=1e-2)
    return adapter


def compute_bytes(arm: str) -> dict:
    # Encoder: 16*24 + 24 + 24*12 + 12 = 708 params -> INT4 weights (336B) + FP32 biases/scales (160B) = 496B
    # Head: 12*24 + 24*24 + 24 + 24*4 + 4 = 988 params -> INT4 weights (480B) + FP32 biases/scales (124B) = 604B
    # Adapter: 12*12 + 12 = 156 params -> FP32 (624B)
    # Activations: 16*4 + 24*4 + 12*4 + 24*4 + 4*4 = 320B
    # State: 24*4 = 96B (+ 16*3*4 = 192B for M01 delay bank)
    # Runtime C99 .text+.rodata: ~4,096B
    if arm in ("random_walk", "mapper_expert"):
        return {"weights": 0, "adapter": 0, "activations": 64, "state": 4, "runtime": 512, "total": 580}
    w = 496 + 604
    ad = 624 if "transfer" in arm or "shuffled" in arm else 0
    act = 320
    st = 288 if "m01" in arm else 96
    rt = 4096
    return {"weights": w, "adapter": ad, "activations": act, "state": st, "runtime": rt, "total": w + ad + act + st + rt}


def main(open_sealed: bool = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tr1 = collect_trajectories(load_split("train_enc1"), modality=1)
    tr2 = collect_trajectories(load_split("train_enc2"), modality=2)
    cal_eps = load_split("calibration")

    splits_to_eval = [("validation", "validation")]
    if open_sealed:
        splits_to_eval = [
            ("sealed_test_id", "sealed_test_id"),
            ("sealed_test_ood_layout", "sealed_test_ood_layout"),
            ("sealed_test_ood_class", "sealed_test_ood_class"),
        ]

    registry = []
    for seed in SEEDS:
        enc1 = train_encoder_recon(tr1, seed=seed)
        head1 = train_head_bptt(enc1, tr1, seed=seed)
        enc2_recon = train_encoder_recon(tr2, seed=seed + 1000)
        enc2_jepa = train_encoder_jepa(tr2, seed=seed + 2000)

        # Quantize to INT4
        enc1.quantize()
        head1.quantize()
        enc2_recon.quantize()
        enc2_jepa.quantize()

        # Byte-matched conventional baseline (jointly trained on mod2, INT4)
        enc2_bm = Encoder(seed=seed + 3000)
        head_bm = train_head_bptt(enc2_bm, tr2, seed=seed + 3000, joint=True)
        enc2_bm.quantize()
        head_bm.quantize()

        ad_recon = fit_transfer_adapter(enc1, enc2_recon, cal_eps, shuffled=False, seed=seed)
        ad_jepa = fit_transfer_adapter(enc1, enc2_jepa, cal_eps, shuffled=False, seed=seed)
        ad_shuf = fit_transfer_adapter(enc1, enc2_recon, cal_eps, shuffled=True, seed=seed)

        arms = {
            "random_walk": (RandomWalkPolicy(), 1),
            "mapper_expert": (MapperExpertPolicy(), 1),
            "reset_state": (PolicyWrapper(enc1, head1, reset_state=True), 1),
            "byte_matched_gru": (PolicyWrapper(enc2_bm, head_bm), 2),
            "native_ceiling": (PolicyWrapper(enc1, head1), 1),
            "recon_transfer": (PolicyWrapper(enc2_recon, head1, adapter=ad_recon), 2),
            "jepa_transfer": (PolicyWrapper(enc2_jepa, head1, adapter=ad_jepa), 2),
            "shuffled_adapter": (PolicyWrapper(enc2_recon, head1, adapter=ad_shuf), 2),
            "recon_transfer_m01": (PolicyWrapper(enc2_recon, head1, adapter=ad_recon, use_m01=True), 2),
        }

        for split_name, _ in splits_to_eval:
            eps = load_split(split_name)
            for arm_name, (pol, mod) in arms.items():
                for reg in REGIMES:
                    res = evaluate_policy(pol, eps, mod, reg, seed)
                    registry.append({
                        "seed": seed,
                        "split": split_name,
                        "arm": arm_name,
                        "regime": reg,
                        "success": res["success"],
                        "bytes": compute_bytes(arm_name)["total"],
                    })
        print(f"Completed seed {seed}")

    out_name = "sealed_results_registry.json" if open_sealed else "val_results_registry.json"
    (RESULTS_DIR / out_name).write_text(json.dumps(registry, indent=2))
    print(f"Saved {len(registry)} rows to results/{out_name}")


if __name__ == "__main__":
    import sys
    open_sealed = "--sealed" in sys.argv
    main(open_sealed=open_sealed)
