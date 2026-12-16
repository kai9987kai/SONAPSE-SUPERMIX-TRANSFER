"""Generate and SHA-256 hash all dataset splits."""
import hashlib
import json
from pathlib import Path
import numpy as np
from task_env import sample_episode

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "manifests"


def make_split(name: str, n: int, families: list, classes: list, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    delays = [3, 5, 7]
    episodes = []
    for i in range(n):
        fam = families[i % len(families)]
        cls = classes[i % len(classes)]
        delay = delays[i % len(delays)]
        episodes.append(sample_episode(fam, cls, delay, rng))
    return {"name": name, "seed": seed, "n": n, "episodes": episodes}


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    splits = [
        ("train_enc1", 2000, ["A", "B", "C"], [0, 1, 2], 1001),
        ("train_enc2", 2000, ["A", "B", "C"], [0, 1, 2], 2002),
        ("calibration", 256, ["A", "B", "C"], [0, 1, 2], 3003),
        ("validation", 512, ["A", "B", "C"], [0, 1, 2], 4004),
        ("sealed_test_id", 512, ["A", "B", "C"], [0, 1, 2], 5005),
        ("sealed_test_ood_layout", 512, ["D"], [0, 1, 2], 6006),
        ("sealed_test_ood_class", 512, ["A", "B", "C"], [3], 7007),
    ]
    hashes = {}
    for name, n, fams, clss, seed in splits:
        data = make_split(name, n, fams, clss, seed)
        path = MANIFEST_DIR / f"{name}.json"
        raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
        path.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        hashes[name] = sha
        print(f"{name}: {n} episodes | sha256={sha[:16]}...")

    (MANIFEST_DIR / "SHA256SUMS.json").write_text(json.dumps(hashes, indent=2))
    print("All manifests generated and hashed.")


if __name__ == "__main__":
    main()
