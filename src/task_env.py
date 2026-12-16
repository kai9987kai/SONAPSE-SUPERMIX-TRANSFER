"""Procedural delayed-cue navigation task family with corrupted sensing."""
import numpy as np
from collections import deque

GRID_SIZE = 9
OBS_DIM = 16
NUM_ACTIONS = 4
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
RAY_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

GOAL_QUADRANTS = {
    0: (1, 2, 1, 2),
    1: (1, 2, 6, 7),
    2: (6, 7, 1, 2),
    3: (6, 7, 6, 7),  # Held-out unseen class
}


def _bfs_dist(grid, start, goal):
    if start == goal:
        return 0
    q = deque([(start, 0)])
    seen = {start}
    while q:
        (r, c), d = q.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr, nc] == 0:
                if (nr, nc) == goal:
                    return d + 1
                if (nr, nc) not in seen:
                    seen.add((nr, nc))
                    q.append(((nr, nc), d + 1))
    return -1


def generate_layout(family: str, rng: np.random.Generator) -> np.ndarray:
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1

    if family == "A":
        # Open + sparse pillars
        for _ in range(5):
            r, c = int(rng.integers(2, 7)), int(rng.integers(2, 7))
            grid[r, c] = 1
    elif family == "B":
        # Two-room divider with doorway
        if rng.random() < 0.5:
            grid[4, 1:-1] = 1
            door = int(rng.integers(2, 7))
            grid[4, door] = 0
        else:
            grid[1:-1, 4] = 1
            door = int(rng.integers(2, 7))
            grid[door, 4] = 0
    elif family == "C":
        # Corridor / L-bend
        grid[3, 2:6] = 1
        grid[3:6, 5] = 1
        if rng.random() < 0.5:
            grid[3, 4] = 0
        else:
            grid[4, 5] = 0
    elif family == "D":
        # Held-out OOD: Four-quadrant maze with offset gates
        grid[4, 1:-1] = 1
        grid[1:-1, 4] = 1
        g1 = int(rng.integers(1, 4))
        g2 = int(rng.integers(5, 8))
        g3 = int(rng.integers(1, 4))
        g4 = int(rng.integers(5, 8))
        grid[4, g1] = 0
        grid[4, g2] = 0
        grid[g3, 4] = 0
        grid[g4, 4] = 0
    else:
        raise ValueError(f"Unknown layout family: {family}")
    return grid


def sample_episode(family: str, goal_class: int, delay: int, rng: np.random.Generator) -> dict:
    r0, r1, c0, c1 = GOAL_QUADRANTS[goal_class]
    for _ in range(100):
        grid = generate_layout(family, rng)
        gr, gc = int(rng.integers(r0, r1 + 1)), int(rng.integers(c0, c1 + 1))
        grid[gr, gc] = 0
        # Sample start in a different position
        sr, sc = int(rng.integers(1, GRID_SIZE - 1)), int(rng.integers(1, GRID_SIZE - 1))
        if grid[sr, sc] == 0 and (sr, sc) != (gr, gc):
            d = _bfs_dist(grid, (sr, sc), (gr, gc))
            if 3 <= d <= 16:
                return {
                    "grid": grid.tolist(),
                    "start": [sr, sc],
                    "goal": [gr, gc],
                    "goal_class": int(goal_class),
                    "family": family,
                    "delay": int(delay),
                    "opt_len": int(d),
                }
    raise RuntimeError(f"Failed to sample valid episode for {family}, class {goal_class}")


def observe(grid: np.ndarray, pos: tuple, goal: tuple, t: int, delay: int, modality: int) -> np.ndarray:
    r, c = pos
    gr, gc = goal
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    if modality == 1:
        # 3x3 local egocentric patch
        idx = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    obs[idx] = float(grid[nr, nc])
                else:
                    obs[idx] = 1.0
                idx += 1
        obs[9] = r / 8.0
        obs[10] = c / 8.0
        if t == 0:
            obs[11] = (gr - r) / 8.0
            obs[12] = (gc - c) / 8.0
            obs[13] = (abs(gr - r) + abs(gc - c)) / 16.0
            obs[14] = 1.0
            obs[15] = 0.0
    elif modality == 2:
        # 8-direction raycasts
        for i, (dr, dc) in enumerate(RAY_DIRS):
            dist = 0
            nr, nc = r + dr, c + dc
            while 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr, nc] == 0:
                dist += 1
                nr += dr
                nc += dc
            obs[i] = dist / 8.0
        # Local wall density
        wall_cnt = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE) or grid[nr, nc] == 1:
                    wall_cnt += 1
        obs[8] = wall_cnt / 9.0
        obs[9] = r / 8.0
        obs[10] = c / 8.0
        if t == 0:
            dy, dx = float(gr - r), float(gc - c)
            norm = np.hypot(dy, dx) + 1e-6
            obs[11] = dy / norm
            obs[12] = dx / norm
            obs[13] = (abs(gr - r) + abs(gc - c)) / 16.0
            obs[14] = 1.0
            obs[15] = 0.0
    else:
        raise ValueError(f"Unknown modality: {modality}")
    return obs


def apply_corruption(obs: np.ndarray, regime: str, rng: np.random.Generator, prev_obs: np.ndarray = None) -> np.ndarray:
    out = obs.copy()
    if regime == "clean":
        return out
    elif regime == "noise_5":
        mask = rng.random(OBS_DIM) < 0.05
        out[mask] = 1.0 - out[mask]
        return out
    elif regime == "noise_10":
        mask = rng.random(OBS_DIM) < 0.10
        out[mask] = 1.0 - out[mask]
        return out
    elif regime == "inverted_col":
        out[1] = -out[1]
        return out
    elif regime == "delay_1":
        return prev_obs.copy() if prev_obs is not None else out
    else:
        raise ValueError(f"Unknown corruption regime: {regime}")


def step_env(grid: np.ndarray, pos: tuple, action: int) -> tuple:
    dr, dc = DIRS[action]
    nr, nc = pos[0] + dr, pos[1] + dc
    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr, nc] == 0:
        return (nr, nc)
    return pos
