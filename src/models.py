"""Kilobyte-scale pure-NumPy models, INT4 quantization, and rarity-weighted adapter."""
import numpy as np
from collections import deque
from task_env import DIRS, GRID_SIZE


def quantize_int4(w: np.ndarray) -> tuple:
    """Symmetric per-tensor INT4 quantization [-7, 7]."""
    max_val = float(np.max(np.abs(w)))
    scale = max_val / 7.0 if max_val > 1e-8 else 1.0
    q = np.clip(np.round(w / scale), -7, 7).astype(np.int8)
    return q, scale


def dequantize_int4(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale)


def bfs_next_action(grid: np.ndarray, pos: tuple, goal: tuple) -> int:
    """Optimal shortest-path action for imitation/teacher supervision."""
    if pos == goal:
        return 0
    q = deque([(goal, 0)])
    dist = {goal: 0}
    while q:
        (r, c), d = q.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr, nc] == 0:
                if (nr, nc) not in dist:
                    dist[(nr, nc)] = d + 1
                    q.append(((nr, nc), d + 1))
    best_a, best_d = 0, 9999
    for a, (dr, dc) in enumerate(DIRS):
        nr, nc = pos[0] + dr, pos[1] + dc
        if (nr, nc) in dist and dist[(nr, nc)] < best_d:
            best_d = dist[(nr, nc)]
            best_a = a
    return best_a


class Encoder:
    """2-layer MLP encoder: 16 -> 24 (tanh) -> 12 (tanh)."""
    def __init__(self, obs_dim=16, hid_dim=24, lat_dim=12, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((obs_dim, hid_dim)) * np.sqrt(2.0 / obs_dim)).astype(np.float32)
        self.b1 = np.zeros(hid_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hid_dim, lat_dim)) * np.sqrt(2.0 / hid_dim)).astype(np.float32)
        self.b2 = np.zeros(lat_dim, dtype=np.float32)
        # Auxiliary decoder for reconstruction objective
        self.Wd = (rng.standard_normal((lat_dim, obs_dim)) * np.sqrt(2.0 / lat_dim)).astype(np.float32)
        self.bd = np.zeros(obs_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> tuple:
        h = np.tanh(x @ self.W1 + self.b1)
        z = np.tanh(h @ self.W2 + self.b2)
        return z, h

    def decode(self, z: np.ndarray) -> np.ndarray:
        return z @ self.Wd + self.bd

    def quantize(self):
        for name in ("W1", "W2"):
            q, s = quantize_int4(getattr(self, name))
            setattr(self, name, dequantize_int4(q, s))

    def param_count(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size


class RecurrentHead:
    """Elman-tanh recurrent policy head: z(12) + h(24) -> h(24) -> logits(4)."""
    def __init__(self, lat_dim=12, hid_dim=24, act_dim=4, seed=0):
        rng = np.random.default_rng(seed)
        self.Wz = (rng.standard_normal((lat_dim, hid_dim)) * np.sqrt(2.0 / lat_dim)).astype(np.float32)
        self.Wh = (rng.standard_normal((hid_dim, hid_dim)) * np.sqrt(1.0 / hid_dim)).astype(np.float32)
        self.bh = np.zeros(hid_dim, dtype=np.float32)
        self.Wo = (rng.standard_normal((hid_dim, act_dim)) * np.sqrt(2.0 / hid_dim)).astype(np.float32)
        self.bo = np.zeros(act_dim, dtype=np.float32)
        self.hid_dim = hid_dim

    def step(self, z: np.ndarray, h_prev: np.ndarray) -> tuple:
        h = np.tanh(z @ self.Wz + h_prev @ self.Wh + self.bh)
        logits = h @ self.Wo + self.bo
        return logits, h

    def quantize(self):
        for name in ("Wz", "Wh", "Wo"):
            q, s = quantize_int4(getattr(self, name))
            setattr(self, name, dequantize_int4(q, s))

    def param_count(self) -> int:
        return self.Wz.size + self.Wh.size + self.bh.size + self.Wo.size + self.bo.size


class LinearAdapter:
    """12x12 + 12 = 156 parameter linear adapter (<= 200 params)."""
    def __init__(self, lat_dim=12):
        self.W = np.eye(lat_dim, dtype=np.float32)
        self.b = np.zeros(lat_dim, dtype=np.float32)

    def fit(self, z_src: np.ndarray, z_tgt: np.ndarray, weights: np.ndarray = None, reg: float = 1e-2):
        n, d = z_src.shape
        X = np.hstack([z_src, np.ones((n, 1), dtype=np.float32)])
        if weights is not None:
            sw = np.sqrt(weights)[:, None]
            Xw = X * sw
            Yw = z_tgt * sw
        else:
            Xw, Yw = X, z_tgt
        reg_mat = np.eye(d + 1, dtype=np.float32) * reg
        reg_mat[-1, -1] = 0.0
        sol = np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ Yw)
        self.W = sol[:d, :].astype(np.float32)
        self.b = sol[d, :].astype(np.float32)

    def forward(self, z: np.ndarray) -> np.ndarray:
        return z @ self.W + self.b

    def param_count(self) -> int:
        return self.W.size + self.b.size


class PolicyWrapper:
    """Wraps Encoder + optional LinearAdapter + RecurrentHead for evaluation."""
    def __init__(self, encoder: Encoder, head: RecurrentHead, adapter: LinearAdapter = None,
                 reset_state: bool = False, use_m01: bool = False):
        self.encoder = encoder
        self.head = head
        self.adapter = adapter
        self.reset_state = reset_state
        self.use_m01 = use_m01
        self.h = np.zeros(head.hid_dim, dtype=np.float32)
        self.obs_buf = []

    def reset(self):
        self.h = np.zeros(self.head.hid_dim, dtype=np.float32)
        self.obs_buf = []

    def __call__(self, obs: np.ndarray, t: int, rng: np.random.Generator) -> int:
        if self.reset_state:
            self.h = np.zeros(self.head.hid_dim, dtype=np.float32)
        x = obs
        if self.use_m01:
            self.obs_buf.append(obs.copy())
            if len(self.obs_buf) > 3:
                self.obs_buf.pop(0)
            # M01 delay-bank consensus: if t > 0 and cue_active==1 in current obs (lagged),
            # or if obs[14] > 0.5 at t==1, use it; otherwise median/consensus of recent observations
            if len(self.obs_buf) >= 2 and np.allclose(self.obs_buf[-1], self.obs_buf[-2]):
                x = self.obs_buf[-1]
        z, _ = self.encoder.forward(x[None, :])
        if self.adapter is not None:
            z = self.adapter.forward(z)
        logits, self.h = self.head.step(z[0], self.h)
        return int(np.argmax(logits))
