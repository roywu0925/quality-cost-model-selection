# Choosing a deblurring method by quality–cost trade-off

## 1. Motivation

Model choice is often made by intuition ("bigger is better"). My earlier study showed no method is uniformly best; behavior reverses across blur types. This project builds a statistical way to choose a method from evidence. Deblurring is the validation case.

## 2. Question

For each blur condition, which method is the cheapest one whose quality loss versus the best method stays within δ?

## 3. Design decisions (frozen before any results)

- **Methods:** Wiener (cheap), DRUNet (mid), diffusion (expensive)
- **Quality:** PSNR (dB)
- **Cost:** FLOPs per image
- **Conditions:** 18 = 2 blur types × 3 blur levels × 3 noise levels
  - Gaussian blur: kernel 25×25, sigma ∈ {1, 2, 3} px (sigma = 2 matches the poster)
  - Motion blur: linear kernel, length ∈ {5, 10, 15} px, angle fixed at 45 degrees
  - Noise: additive Gaussian, sigma ∈ {0.01, 0.03, 0.05} on a [0, 1] intensity scale (0.03 matches the poster)
  - Images are 256×256 RGB; blur is applied by circular convolution; every method receives the same saved observation for a given image and condition
- **Data:** the same 60 ImageNet validation images as my CSC2529 poster; 10 for tuning, 50 held out
- **Selection rule:** among methods with PSNR within δ of the best, pick the lowest FLOPs; report δ ∈ {0.2, 0.5, 1.0} dB
- **Estimator:** classical statistical estimation of noise level and blur type/level from the input image only (no trained network)
- **Validation:** compare adaptive selection vs always-Wiener vs always-diffusion on the 50 held-out images
- **Uncertainty:** paired bootstrap, 95% CI

## 4. Known limitations

- PSNR cannot separate lost detail from invented detail
- No oracle baseline, so estimator error cannot be separated from rule quality
- FLOPs is not real wall-clock speed
- Two blur types, one image set
- The tuning/held-out split was redrawn with a fixed seed (2026) because the poster's original split was not recorded; it differs from the poster's split.
- Motion blur uses synthetic linear kernels, not the Levin kernel used in the poster, so motion results are not directly comparable to the poster.

## 5. Change policy

These decisions are fixed before running experiments. Any later change must be logged in the Changelog section below with the date and reason.

## Changelog

- **2026-12-13:** Split of 10 tuning / 50 held-out redrawn with fixed seed 2026 (script: scripts/make_split.py, output: data/split.json), because the poster's original split and code were not recoverable.
- **2026-12-13:** Filled in the concrete values of the 18 conditions (they were unspecified in the original spec: only counts were fixed). Motion blur uses synthetic linear kernels instead of the poster's Levin kernel.
