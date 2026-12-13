"""Build the frozen blurred + noisy observations for all 18 conditions.

Forward model (docs/PROJECT_SPEC.md, "Conditions"):  y = Hx + n, not clipped.
  - x: clean 256x256 RGB image, float in [0, 1]
  - H: circular convolution (FFT, per channel) with a 25x25 kernel, centered so
       the image is not shifted
  - n: additive Gaussian noise, seeded from (2026, image index, condition index)

Outputs
  data/kernels/<blur_id>.npy                         float64 kernels, sum 1
  data/observations/<condition_id>/<image_stem>.npy  float32 observations (git-ignored)
  data/observations_manifest.json                    parameters + sha256 of every file
  data/observation_check.csv                         mean PSNR(y, x) on held-out images

Deterministic: rerunning gives byte-identical files.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

BASE_SEED = 2026
KSIZE = 25                      # kernel canvas, odd so it has a center pixel
KCENTER = KSIZE // 2            # 12
GAUSS_SIGMAS = [1, 2, 3]        # px
MOTION_LENGTHS = [5, 10, 15]    # px
MOTION_ANGLE_DEG = 45.0
NOISE_SIGMAS = [0.01, 0.03, 0.05]
MOTION_SUBSAMPLES = 10001       # points sampled along the motion segment

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = REPO_ROOT / "imagenet_val"
DATA_DIR = REPO_ROOT / "data"
KERNEL_DIR = DATA_DIR / "kernels"
OBS_DIR = DATA_DIR / "observations"
SPLIT_PATH = DATA_DIR / "split.json"
MANIFEST_PATH = DATA_DIR / "observations_manifest.json"
CHECK_PATH = DATA_DIR / "observation_check.csv"


# ---------------------------------------------------------------- kernels

def gaussian_kernel(sigma):
    r = np.arange(KSIZE) - KCENTER
    yy, xx = np.meshgrid(r, r, indexing="ij")
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def motion_kernel(length, angle_deg):
    """Antialiased straight line of Euclidean length `length` px through the
    kernel center. Angle is counter-clockwise from the +x axis with rows
    pointing down, so 45 degrees runs from bottom-left to top-right.
    Each of many points along the segment is spread over its 4 neighbouring
    pixels by bilinear weights."""
    theta = np.deg2rad(angle_deg)
    t = np.linspace(-length / 2.0, length / 2.0, MOTION_SUBSAMPLES)
    cols = KCENTER + t * np.cos(theta)
    rows = KCENTER - t * np.sin(theta)
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    fr, fc = rows - r0, cols - c0
    k = np.zeros((KSIZE, KSIZE))
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc),
                      (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        np.add.at(k, (r0 + dr, c0 + dc), w)
    return k / k.sum()


def blur_specs():
    """(blur_id, params, kernel) in the frozen order: Gaussian then motion."""
    specs = []
    for s in GAUSS_SIGMAS:
        specs.append((f"gauss_s{s}", {"type": "gaussian", "sigma_px": s,
                                      "kernel_size": KSIZE}, gaussian_kernel(s)))
    for length in MOTION_LENGTHS:
        specs.append((f"motion_l{length}", {"type": "motion_linear", "length_px": length,
                                            "angle_deg": MOTION_ANGLE_DEG, "antialiased": True,
                                            "kernel_size": KSIZE},
                      motion_kernel(length, MOTION_ANGLE_DEG)))
    return specs


def condition_list(blurs):
    """Condition index = position in this list (used in the noise seed)."""
    conds = []
    for blur_id, params, kernel in blurs:
        for ns in NOISE_SIGMAS:
            conds.append({"id": f"{blur_id}_n{ns}", "blur_id": blur_id,
                          "blur": params, "noise_sigma": ns, "kernel": kernel})
    return conds


# ---------------------------------------------------------------- forward model

def kernel_otf(kernel, shape):
    """Zero-pad the kernel to the image size and roll its center to (0, 0), so
    circular convolution does not shift the image."""
    pad = np.zeros(shape)
    pad[:KSIZE, :KSIZE] = kernel
    pad = np.roll(pad, (-KCENTER, -KCENTER), axis=(0, 1))
    return np.fft.rfft2(pad)


def circular_blur(img, otf):
    """img: (H, W, C) float64. Per-channel circular convolution via FFT."""
    spec = np.fft.rfft2(img, axes=(0, 1))
    return np.fft.irfft2(spec * otf[:, :, None], s=img.shape[:2], axes=(0, 1))


def noise_rng(image_index, cond_index):
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, image_index, cond_index]))


def psnr(y, x):
    mse = np.mean((y.astype(np.float64) - x.astype(np.float64)) ** 2)
    return 10.0 * np.log10(1.0 / mse)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_image(path):
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return arr


# ---------------------------------------------------------------- main

def main():
    files = sorted(IMAGE_DIR.glob("*.png"))
    held_out = set(json.loads(SPLIT_PATH.read_text())["held_out"])
    blurs = blur_specs()
    conds = condition_list(blurs)

    # Check 1: kernels sum to 1, and save them.
    print("Check 1: kernel sums (must be 1 within 1e-6)")
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    kernel_hashes = {}
    ok1 = True
    for blur_id, _, k in blurs:
        dev = abs(k.sum() - 1.0)
        ok1 &= dev <= 1e-6
        print(f"  {blur_id:<10} sum-1 = {k.sum() - 1.0:+.2e}  {'OK' if dev <= 1e-6 else 'FAIL'}")
        path = KERNEL_DIR / f"{blur_id}.npy"
        np.save(path, k)
        kernel_hashes[blur_id] = sha256(path)

    # Check 2: a single bright pixel at the image center comes back as the
    # kernel centered at that same pixel.
    print("Check 2: impulse at image center returns the kernel at the same place")
    shape = (256, 256)
    c = (shape[0] // 2, shape[1] // 2)
    ok2 = True
    for blur_id, _, k in blurs:
        delta = np.zeros(shape + (1,))
        delta[c[0], c[1], 0] = 1.0
        out = circular_blur(delta, kernel_otf(k, shape))[:, :, 0]
        expected = np.zeros(shape)
        expected[c[0] - KCENTER:c[0] + KCENTER + 1, c[1] - KCENTER:c[1] + KCENTER + 1] = k
        err = np.abs(out - expected).max()
        peak = tuple(int(v) for v in np.unravel_index(np.argmax(out), shape))
        good = err < 1e-12
        ok2 &= good
        print(f"  {blur_id:<10} max|out-expected| = {err:.1e}  argmax = {peak}  "
              f"{'OK' if good else 'FAIL'}")

    if not (ok1 and ok2):
        raise SystemExit("Kernel checks failed; no observations written.")

    # Build observations.
    clean = [load_image(p).astype(np.float64) for p in files]
    otfs = {blur_id: kernel_otf(k, clean[0].shape[:2]) for blur_id, _, k in blurs}
    obs_hashes = {}
    psnr_rows = []
    for ci, cond in enumerate(conds):
        out_dir = OBS_DIR / cond["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        hashes = {}
        psnrs = []
        for ii, (path, x) in enumerate(zip(files, clean)):
            hx = circular_blur(x, otfs[cond["blur_id"]])
            n = noise_rng(ii, ci).standard_normal(x.shape) * cond["noise_sigma"]
            y = (hx + n).astype(np.float32)          # not clipped
            out_path = out_dir / f"{path.stem}.npy"
            np.save(out_path, y)
            hashes[out_path.name] = sha256(out_path)
            if path.name in held_out:
                psnrs.append(psnr(y, x))
        obs_hashes[cond["id"]] = hashes
        psnr_rows.append((cond["id"], len(psnrs), float(np.mean(psnrs)), float(np.std(psnrs, ddof=1))))

    # Check 3: mean PSNR(y, x) over held-out images.
    print(f"Check 3: mean PSNR of observation vs clean, {psnr_rows[0][1]} held-out images")
    print(f"  {'condition':<20} {'mean dB':>8} {'sd dB':>7}")
    for cid, _, m, s in psnr_rows:
        note = "   <- poster reported ~23.07" if cid == "gauss_s2_n0.03" else ""
        print(f"  {cid:<20} {m:8.2f} {s:7.2f}{note}")
    with CHECK_PATH.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition_id", "n_images", "mean_psnr_db", "sd_psnr_db"])
        for cid, nimg, m, s in psnr_rows:
            w.writerow([cid, nimg, f"{m:.4f}", f"{s:.4f}"])

    manifest = {
        "script": "scripts/make_observations.py",
        "forward_model": "y = Hx + n, circular convolution (FFT, per channel), "
                         "kernel centered (no shift), not clipped",
        "image_dir": "imagenet_val",
        "image_value_range": "PNG uint8 / 255 -> [0, 1]",
        "observation_dtype": "float32",
        "noise_seed": "numpy default_rng(SeedSequence([2026, image_index, condition_index])); "
                      "image_index = position in sorted file names, "
                      "condition_index = position in 'conditions'",
        "numpy_version": np.__version__,
        "images": {p.name: sha256(p) for p in files},
        "kernels": {b: {"path": f"data/kernels/{b}.npy", "sha256": h}
                    for b, h in kernel_hashes.items()},
        "conditions": [
            {"index": ci, "id": cond["id"], "blur_id": cond["blur_id"],
             "blur": cond["blur"], "noise_sigma": cond["noise_sigma"],
             "dir": f"data/observations/{cond['id']}",
             "files": obs_hashes[cond["id"]]}
            for ci, cond in enumerate(conds)
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    n_files = sum(len(h) for h in obs_hashes.values())
    print(f"Wrote {n_files} observations, {len(blurs)} kernels, "
          f"{MANIFEST_PATH.relative_to(REPO_ROOT)}, {CHECK_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
