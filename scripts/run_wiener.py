"""Wiener baseline: tune K per condition on the 10 tuning images, evaluate on
the 50 held-out images.

Outputs
  results/wiener_psnr.csv   condition_id, image, psnr_db   (held-out images)
  results/wiener_K.json     chosen K per condition (+ grid and edge flag)
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.common import circular_blur, kernel_otf  # noqa: E402
from src.metrics import psnr  # noqa: E402
from src.wiener import wiener_deblur  # noqa: E402

K_GRID = np.logspace(-4, 0, 21)

IMAGE_DIR = REPO_ROOT / "imagenet_val"
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def load_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def main():
    split = json.loads((DATA_DIR / "split.json").read_text())
    manifest = json.loads((DATA_DIR / "observations_manifest.json").read_text())
    conditions = manifest["conditions"]
    kernels = {b: np.load(REPO_ROOT / info["path"]) for b, info in manifest["kernels"].items()}

    names = split["tuning"] + split["held_out"]
    clean = {n: load_image(IMAGE_DIR / n) for n in names}

    # Sanity check a: noise-free blur, K = 1e-8. Wiener output must equal the
    # theoretical result ifft2(|H|^2 / (|H|^2 + K) * fft2(x)), with H built
    # independently of src.common (centered kernel + ifftshift, full fft2).
    K_check = 1e-8
    x0_name = split["held_out"][0]
    x0 = clean[x0_name].astype(np.float64)
    print(f"Check a: noise-free blur of {x0_name}, K = {K_check:g}: "
          "max|Wiener - theory| must be < 1e-6")
    noise_free_psnr = {}
    for blur_id, k in kernels.items():
        hx = circular_blur(x0, kernel_otf(k, x0.shape[:2]))
        x_w = wiener_deblur(hx, k, K_check)

        big = np.zeros(x0.shape[:2])
        r0 = x0.shape[0] // 2 - k.shape[0] // 2
        c0 = x0.shape[1] // 2 - k.shape[1] // 2
        big[r0:r0 + k.shape[0], c0:c0 + k.shape[1]] = k
        H = np.fft.fft2(np.fft.ifftshift(big))
        filt = np.abs(H) ** 2 / (np.abs(H) ** 2 + K_check)
        x_theory = np.real(np.fft.ifft2(np.fft.fft2(x0, axes=(0, 1)) * filt[:, :, None],
                                        axes=(0, 1)))

        err = np.abs(x_w - x_theory).max()
        noise_free_psnr[blur_id] = psnr(x0, x_w)
        print(f"  {blur_id:<10} max|diff| = {err:.1e}  {'OK' if err < 1e-6 else 'FAIL'}")
    print("  Noise-free PSNR at K = 1e-8 (info, not a pass/fail test):")
    for blur_id, p in noise_free_psnr.items():
        print(f"    {blur_id:<10} {p:6.2f} dB")

    rows = []
    chosen = {}
    table = []
    edge_warnings = []
    for cond in conditions:
        cid, k = cond["id"], kernels[cond["blur_id"]]
        obs = {n: np.load(REPO_ROOT / cond["dir"] / (Path(n).stem + ".npy")) for n in names}

        tune_means = np.array([
            np.mean([psnr(clean[n], wiener_deblur(obs[n], k, K)) for n in split["tuning"]])
            for K in K_GRID])
        best = int(np.argmax(tune_means))
        K_best = float(K_GRID[best])
        at_edge = best in (0, len(K_GRID) - 1)
        if at_edge:
            edge_warnings.append(cid)
            print(f"WARNING: {cid}: chosen K = {K_best:.3g} is at the edge of the grid")
        chosen[cid] = {"K": K_best, "grid_index": best, "at_grid_edge": at_edge,
                       "mean_tuning_psnr_db": float(tune_means[best])}

        p_in, p_w, p_inv = [], [], []
        for n in split["held_out"]:
            x = clean[n]
            pw = psnr(x, wiener_deblur(obs[n], k, K_best))
            rows.append((cid, n, pw))
            p_w.append(pw)
            p_in.append(psnr(x, obs[n]))
            p_inv.append(psnr(x, wiener_deblur(obs[n], k, K_GRID[0])))
        table.append((cid, K_best, np.mean(p_in), np.mean(p_w), np.mean(p_inv)))

    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "wiener_psnr.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition_id", "image", "psnr_db"])
        for cid, n, p in rows:
            w.writerow([cid, n, f"{p:.4f}"])
    (RESULTS_DIR / "wiener_K.json").write_text(json.dumps(
        {"K_grid": [float(v) for v in K_GRID],
         "selection": "max mean PSNR on the 10 tuning images (data/split.json)",
         "conditions": chosen}, indent=2) + "\n")

    n_ho = len(split["held_out"])
    print(f"\nWiener on {n_ho} held-out images (PSNR after clipping to [0, 1])")
    print("Check b: last column = smallest K in grid (1e-4), near inverse filter")
    print(f"  {'condition':<18} {'K':>9} {'input':>7} {'Wiener':>7} {'gain':>6}  {'K=1e-4':>7}")
    for cid, K, pin, pw, pinv in table:
        print(f"  {cid:<18} {K:9.2e} {pin:7.2f} {pw:7.2f} {pw - pin:+6.2f}  {pinv:7.2f}")
    print(f"\nEdge-of-grid choices: {len(edge_warnings)}"
          + (f" ({', '.join(edge_warnings)})" if edge_warnings else ""))
    print("Wrote results/wiener_psnr.csv, results/wiener_K.json")


if __name__ == "__main__":
    main()
