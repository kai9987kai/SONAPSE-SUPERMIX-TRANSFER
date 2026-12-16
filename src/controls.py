"""Phase 1: Algorithmic & baseline controls."""
import numpy as np


class RandomWalkPolicy:
    def reset(self):
        pass

    def __call__(self, obs: np.ndarray, t: int, rng: np.random.Generator) -> int:
        return int(rng.integers(0, 4))


class MapperExpertPolicy:
    """Strongest reactive/mapper control without learned weights.
    Uses t=0 cue to pick initial heading, then follows open corridor / avoids walls.
    """
    def __init__(self):
        self.last_dir = 0

    def reset(self):
        self.last_dir = 0

    def __call__(self, obs: np.ndarray, t: int, rng: np.random.Generator) -> int:
        # obs[11:13] has (dy, dx) at t=0 when cue is active (obs[14] > 0.5)
        if obs[14] > 0.5:
            dy, dx = obs[11], obs[12]
            if abs(dy) >= abs(dx):
                self.last_dir = 0 if dy < 0 else 1
            else:
                self.last_dir = 2 if dx < 0 else 3
        # Check if preferred direction is blocked in 3x3 patch (for mod1: U=obs[1], D=obs[7], L=obs[3], R=obs[5])
        wall_idx = {0: 1, 1: 7, 2: 3, 3: 5}
        if obs[wall_idx[self.last_dir]] > 0.5:
            # Try another open direction
            open_dirs = [d for d, idx in wall_idx.items() if obs[idx] <= 0.5]
            if open_dirs:
                self.last_dir = int(open_dirs[int(rng.integers(0, len(open_dirs)))])
        return self.last_dir
