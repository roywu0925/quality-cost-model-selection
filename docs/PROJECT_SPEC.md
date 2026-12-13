# Choosing a deblurring method by quality–cost trade-off

## 1. Motivation

Model choice is often made by intuition ("bigger is better"). My earlier study showed no method is uniformly best; behavior reverses across blur types. This project builds a statistical way to choose a method from evidence. Deblurring is the validation case.

## 2. Question

For each blur condition, which method is the cheapest one whose quality loss versus the best method stays within δ?

## 3. Design decisions (frozen before any results)

- **Methods:** Wiener (cheap), DRUNet (mid), diffusion (expensive)
- **Quality:** PSNR (dB)
- **Cost:** FLOPs per image
- **Conditions:** {Gaussian, motion} × 3 blur levels × 3 noise levels = 18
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

## 5. Change policy

These decisions are fixed before running experiments. Any later change must be logged in the Changelog section below with the date and reason.

## Changelog

No changes yet.
