"""Draw the fixed 10 tuning / 50 held-out split of the ImageNet validation images.

Deterministic: the same input folder always gives the same data/split.json.
Run from anywhere: paths are resolved relative to the repo root.
"""

import json
from pathlib import Path

import numpy as np

SEED = 2026
N_TUNING = 10

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = REPO_ROOT / "imagenet_val"
OUT_PATH = REPO_ROOT / "data" / "split.json"


def main():
    files = sorted(p.name for p in IMAGE_DIR.glob("*.png"))
    if len(files) <= N_TUNING:
        raise SystemExit(f"Expected more than {N_TUNING} PNG files in {IMAGE_DIR}, found {len(files)}")

    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(files))
    shuffled = [files[i] for i in order]

    split = {
        "seed": SEED,
        "n_total": len(files),
        "tuning": sorted(shuffled[:N_TUNING]),
        "held_out": sorted(shuffled[N_TUNING:]),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(split, indent=2) + "\n")

    print(f"seed={SEED}  n_total={split['n_total']}  "
          f"tuning={len(split['tuning'])}  held_out={len(split['held_out'])}")
    print("tuning images:")
    for name in split["tuning"]:
        print(f"  {name}")
    print(f"wrote {OUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
