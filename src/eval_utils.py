"""Evaluation harness and paired bootstrap CI utilities."""
import json
from pathlib import Path
import numpy as np
from task_env import observe, apply_corruption, step_env

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "manifests"
REGIMES = ["clean", "noise_5", "noise_10", "inverted_col", "delay_1"]
SEEDS = [101, 202, 303, 404, 505]


def load_split(name: str) -> list:
    data = json.loads((MANIFEST_DIR / f"{name}.json").read_text())
    return data["episodes"]


def evaluate_policy(policy_fn, episodes: list, modality: int, regime: str, seed: int, max_steps: int = 24) -> dict:
    rng = np.random.default_rng(seed)
    successes = []
    for ep in episodes:
        grid = np.array(ep["grid"], dtype=np.int32)
        pos = tuple(ep["start"])
        goal = tuple(ep["goal"])
        delay = ep["delay"]
        if hasattr(policy_fn, "reset"):
            policy_fn.reset()
        prev_obs = None
        reached = False
        for t in range(max_steps):
            raw_obs = observe(grid, pos, goal, t, delay, modality)
            obs = apply_corruption(raw_obs, regime, rng, prev_obs=prev_obs)
            prev_obs = raw_obs
            action = policy_fn(obs, t, rng)
            pos = step_env(grid, pos, action)
            if pos == goal:
                reached = True
                break
        successes.append(1.0 if reached else 0.0)
    arr = np.array(successes, dtype=np.float64)
    return {"success": float(arr.mean()), "per_ep": arr}


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
