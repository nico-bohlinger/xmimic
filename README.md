# XMimic

**Whole-body motion tracking for the Unitree G1 in 5.9 seconds.** XMimic v4 reaches BlinkMimic's target on all 40 LAFAN1
clips in **5.9 s** on 4 H100s (**17.3 s** on 1 H100) — **32.4× faster than BlinkMimic** (`3.19 min`), **8.8× faster than
XMimic v1** (`51.7 s`), **1.4× faster than XMimic v2** (`8.4 s`), and **1.08× faster than XMimic v3** (`6.4 s`), with 8/8
seeds passing and 0/40 failed clips in the exact untouched `v1` MuJoCo Warp evaluator.

Paper (v1): [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://arxiv.org/pdf/2611.20452)
(Nico Bohlinger, Jan Peters, 2026), alongside [XSoma](https://github.com/nico-bohlinger/xsoma). Earlier releases are
tagged `v1`, `v2`, and `v3` (run `python train.py` without `--form` for the original BlinkMimic-matched v1 setup).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_dark.png">
  <img alt="Time to target on H100: BlinkMimic, InstantTrack v1.3, XMimic v1, v2, v3, and v4 on 1 and 4 GPUs" src="figures/time_to_target.png">
</picture>

<p align="center"><img src="figures/xmimic.gif" width="720" alt="XMimic whole-body motion tracking on the Unitree G1"></p>
<p align="center"><sub>The Unitree G1 driven by an XMimic policy across LAFAN1 clips, replayed in MuJoCo on CPU.</sub></p>

## Results

Every 100th checkpoint is evaluated on all 40 LAFAN1 clips × 4 replicas in the untouched `v1` MuJoCo Warp evaluator.
Target: normalized return ≥ 0.82 with 0/40 failed clips, held for 3 consecutive checkpoints (compilation excluded).

| method | GPUs | runs | it/s | first ≥ 0.82 (s) | held ×3 (s) | speedup | GPU-min to target |
|---|---:|---:|---:|---:|---:|---:|---:|
| BlinkMimic | 1 | 5 | 9.1 | 135.1 (116.4–150.7) | 191.4 (162.1–234.5) | 1.00× | 3.19 |
| InstantTrack v1.3 | 1 | 2 | 10.2 | 114.1 (108.8–119.5) | 198.8 (140.2–257.5) | 0.96× | 3.31 |
| XMimic v1, 1 GPU | 1 | 8 | 12.0 | 102.6 (92.3–118.7) | 147.9 (118.5–205.4) | 1.29× | 2.47 |
| XMimic v1, 4 GPUs | 4 | 4 | 38.8 | 42.1 (41.4–43.9) | 51.7 (46.4–57.0) | 3.70× | 3.45 |
| XMimic v2, 4 GPUs | 4 | 8 | 89.0 | 7.3 (6.8–7.9) | 8.4 (6.8–10.0) | 22.8× | 0.56 |
| XMimic v3, 1 GPU | 1 | 8 | 40.2 | 15.5 (15.0–17.6) | 16.7 (15.0–25.0) | 11.5× | 0.28 |
| XMimic v3, 4 GPUs | 4 | 8 | 115.2 | 5.7 (5.3–6.3) | 6.4 (5.5–7.7) | 30.0× | 0.43 |
| **XMimic v4, 1 GPU** (`best1`) | 1 | 8 | 39.7 | 15.7 (15.4–17.6) | **17.3 (15.5–20.4)** | **11.1×** | **0.29** |
| **XMimic v4, 4 GPUs** (`best4`) | 4 | 8 | 117.7 | 5.4 (5.4–5.5) | **5.9 (5.4–7.1)** | **32.4×** | **0.39** |

- **Same-node control:** matched v1 controls on the same H100 80 GB SXM node take `61.5 s` (4 GPUs, **10.4×** slower) and `174.8 s` (1 GPU, **10.1×** slower).
- **Quality & throughput:** `best4` reaches `0.860` mean return at 1,300 iterations (vs `0.849` in v3) and `0.899` with `0/40` failed clips after 2.02 minutes (`15,002` iterations), running at `124.4 it/s` steady-state (`117.7 it/s` whole-run average); `best1` reaches `0.883` with `0/40` failed clips after 2.30 minutes (`5,500` iterations).
- **Warm compilation:** AOT caching cuts `best4` compile time from `82.4 s` cold (`145.5 s` cold wall) to `14.0–14.6 s` warm on the same node (cross-node proof on `cn27` with `cn01` excluded: `tier1=9, compiled=0` in `4.7 s`, `15.1 s` total compile, `77.1 s` wall), and `best1` to `4.1–4.4 s` warm (`131.9–139.6 s` cold).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning_curves_dark.png">
  <img alt="Learning curves: evaluation return and failed clips against training time" src="figures/learning_curves.png">
</picture>

<details>
<summary><b>Every layout</b> (v1, v2, v3, and v4, 1–4 GPUs)</summary>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/time_to_target_all_dark.png">
  <img alt="Time to target of every layout (v1, v2, v3, and v4)" src="figures/time_to_target_all.png">
</picture>

| method | GPUs | runs | it/s | first ≥ 0.82 (s) | held ×3 (s) | speedup | GPU-min to target |
|---|---:|---:|---:|---:|---:|---:|---:|
| BlinkMimic | 1 | 5 | 9.1 | 135.1 (116.4–150.7) | 191.4 (162.1–234.5) | 1.00× | 3.19 |
| InstantTrack v1.3 | 1 | 2 | 10.2 | 114.1 (108.8–119.5) | 198.8 (140.2–257.5) | 0.96× | 3.31 |
| XMimic v1, 1 GPU | 1 | 8 | 12.0 | 102.6 (92.3–118.7) | 147.9 (118.5–205.4) | 1.29× | 2.47 |
| v1, 1 GPU + probe process (FP1) | 1 | 4 | 11.8 | 109.9 (104.4–114.6) | 145.2 (115.6–182.6) | 1.32× | 2.42 |
| v1, 2 GPUs: trainer \| prober (FP) | 2 | 4 | 16.0 | 95.5 (94.9–96.1) | 126.2 (113.3–139.1) | 1.52× | 4.21 |
| v1, 2 GPUs: actor \| learner (AL) | 2 | 4 | 25.2 | 56.0 (50.3–61.9) | 83.6 (69.8–108.9) | 2.29× | 2.79 |
| v1, 3 GPUs: actor \| learner \| prober (ALP) | 3 | 2 | 25.8 | 54.1 (52.0–56.3) | 76.8 (60.1–93.4) | 2.49× | 3.84 |
| v1, 3 GPUs: actor \| world model \| policy (AWL) | 3 | 4 | 36.4 | 42.4 (40.3–43.3) | 65.7 (56.8–84.3) | 2.91× | 3.28 |
| v1, 4 GPUs: actor \| world model \| policy \| prober (AWLP) | 4 | 4 | 38.8 | 42.1 (41.4–43.9) | 51.7 (46.4–57.0) | 3.70× | 3.45 |
| v2, 1 GPU (best1) | 1 | 8 | 23.5 | 24.0 (23.9–24.0) | 26.4 (23.9–39.5) | 7.25× | 0.44 |
| v2, 2 GPUs: AL + WM tail (best2) | 2 | 4 | 40.5 | 15.1 (14.4–16.8) | 19.7 (14.7–26.1) | 9.72× | 0.66 |
| v2, 3 GPUs: AWL + 7 WM fits (best3) | 3 | 4 | 55.7 | 7.5 (7.0–8.7) | 11.4 (8.7–13.3) | 16.7× | 0.57 |
| v2, 4 GPUs: 2-learner pair AWLL (best4) | 4 | 8 | 89.0 | 7.3 (6.8–7.9) | 8.4 (6.8–10.0) | 22.8× | 0.56 |
| v3, 1 GPU (best1) | 1 | 8 | 40.2 | 15.5 (15.0–17.6) | 16.7 (15.0–25.0) | 11.5× | 0.28 |
| v3, 4 GPUs: 2-learner pair AWLL (best4) | 4 | 8 | 115.2 | 5.7 (5.3–6.3) | 6.4 (5.5–7.7) | 30.0× | 0.43 |
| v4, 1 GPU (best1) | 1 | 8 | 39.7 | 15.7 (15.4–17.6) | 17.3 (15.5–20.4) | 11.1× | 0.29 |
| v4, 4 GPUs: 2-learner pair AWLL (best4) | 4 | 8 | 117.7 | 5.4 (5.4–5.5) | **5.9 (5.4–7.1)** | **32.4×** | 0.39 |

</details>

<details>
<summary><b>How we measured &amp; caveats</b></summary>

<br>

- **Hardware:** v4, v3, v2, and matched v1 controls (`results/xmimic_v1_*_h100`) ran on NVIDIA H100 80 GB SXM GPUs; original v1 and baseline runs remain in [`results/`](results/).
- **Training vs evaluation physics:** v4 trains with NablaEngine 1.0.5 (`--nabla_iters 30`) and training-only `--term_rot 1.5`; every reported score is evaluated in the untouched `v1` MuJoCo Warp evaluator (`--reps 4 --group 25`, 40 clips from frame 0, friction 1.0, no noise).
- **Clock & baselines:** XMimic compiles before its training clock starts. BlinkMimic (`d264658`) and InstantTrack v1.3 (`9474e74`) compile inside their loop; that one-time cost is subtracted via [`tools/exclude_compile.py`](tools/exclude_compile.py). Run a short warm-up once to populate compilation caches before timing.
- **Opt-in hardware-ready presets:** `--form sim2real1` and `--form sim2real4` enable hardware-ready domain randomization, action delay, IMU noise, and self-collision regularization (`xmimic/self_col.py`) with zero overhead on `best*`; `sim2real4` passes **11/11** checks in [`tools/eval_sim2real.py`](tools/eval_sim2real.py) (`cad_col` 25.4–43.2 mm).
- **Reproducibility:** every number and figure is generated from [`results/`](results/) by [`tools/make_figures.py`](tools/make_figures.py). Running `train.py` without `--form` (or checking out tag `v1`) reproduces BlinkMimic's exact v1 algorithm on MuJoCo Warp.

</details>

## What changed in v4

- **Two-tier AOT & cross-node caching (`xmimic/aot_cache.py`):** persistent per-architecture autotune and AOT executable caching (`XMIMIC_AOT_CACHE=1`, `XMIMIC_CROSS_NODE_CACHE=1`, `XMIMIC_COMPILE_WORKERS=2`, `XMIMIC_COMPILE_LPT=1`, `XMIMIC_LLVM_PAR=0`), cutting warm `best4` compile time to `14.0–14.6 s` and `best1` to `4.1–4.4 s`.
- **Faster kernels & 4-GPU learner pairing (`native/xmk.cpp`, `xmimic/fast.py`, `xmimic/multi_gpu.py`):** `XMK_VEC8=2` vectorized FFI kernels, bf16 Huber norm (`hnbf16`), RMS-based gradient clipping (`XMIMIC_GCLIP_MODE=rms`), and unified pair gradients (`XMIMIC_UNIFY_PAIR_GRADS=1`), pushing `best4` steady-state throughput to `124.4 it/s`.
- **SO(3) strapdown WM & symmetric HL-Gauss critic:** strapdown rotation integration in the world model (`--wm_strapdown 1`) with 30-iteration NablaEngine (`--nabla_iters 30`), 3-step Polar Express NorMuon (`--ns_steps 3`), and a mirror-symmetric HL-Gauss RMSNorm NorMuon critic (`--critic_sym 1 --critic_hlg 1 --critic_hlg_atoms 32 --critic_hlg_zero_init 1 --critic_vclip_sym 1 --critic_norm rms --critic_hidden 512,256 --critic_muon 1 --critic_normuon 1`).
- **Schedule polish:** fixed LR decay timing with cosine schedule and weight decay (`--lr_decay_fix 1 --pi_lr_cos 1 --pi_wd 1e-4`) plus annealed policy EMA (`--pi_ema 0.92 --pi_ema_end 0.992 --pi_ema_ramp 550`), raising final return and removing tail clip failures across all 8 seeds.

## How to run

Linux with NVIDIA GPUs and CUDA 12 (Warp's PyPI wheel needs driver ≥ 580; on driver 570 install `warp_lang-1.19.0+cu12` from [NVIDIA Warp releases](https://github.com/NVIDIA/warp/releases)).

**1. Evaluation & v1 environment (Python 3.11):**

```bash
pip install -r requirements.txt
bash tools/download_data.sh        # 40 G1 LAFAN1 clips and G1 meshes
```

**2. v4 fast training environment (Python 3.12 + NablaEngine 1.0.5 + nvcc 12.8):**

```bash
. tools/fast_env.sh                          # builds once under ~/.xm_fast and exports PY_TRAIN
bash run_best.sh best4 runs/b4_warm 0 0.25   # warm up compilation caches once
bash run_best.sh best4 runs/b4 0 0.30        # 4 GPUs (builds FFI kernels, manages local MPS, trains & evaluates)
bash run_best.sh best1 runs/b1 0 0.65        # 1 GPU (also best2, best3, sim2real1, sim2real4)
```

**Original v1 (exact BlinkMimic algorithm):** run `python train.py --layout AWLP --log_dir runs/awlp` (or checkout tag `v1`).

<details>
<summary><b>Verification scripts and repository layout</b></summary>

<br>

```bash
python tools/make_figures.py                     # regenerate README figures and tables from results/
JAX_PLATFORMS=cpu python tests/test_fast_equiv.py         # 27 fast learner vs reference checks (CPU)
JAX_PLATFORMS=cpu python tests/test_reward_parity.py      # 4-way reward parity check (CPU)
JAX_PLATFORMS=cpu python tests/test_compile_cache_v4.py   # AOT & compile cache checks (CPU)
$PY_TRAIN tools/v4_ffi_check.py                           # verify v4 FFI kernels (GPU)
$PY_TRAIN tools/gen_step_kernel.py --check                # verify generated FFI step kernel
$PY_TRAIN tools/step_check.py                             # verify & time step FFI kernel (GPU)
$PY_TRAIN tools/rms_check.py                              # verify & time imagination RMSNorm+SiLU kernel (GPU)
$PY_TRAIN tools/rmsfit_check.py                           # verify & time WM-fit RMSNorm+SiLU kernel (GPU)
```

```
train.py       entry point (--form best1..best4 / mach1 / mach4 / sim2real1 / sim2real4, or v1 --layout)
run_best.sh    end-to-end v4 launcher (FFI build, local MPS, train, MuJoCo Warp eval)
native/        custom CUDA XLA FFI kernels (xmk.cpp, xmdev.cpp, build_xmk.sh)
xmimic/        trainer, aot_cache.py, NablaEngine & MuJoCo Warp sim, sym.py, self_col.py, FFI bindings, multi-GPU layouts, evaluator
results/       per-run CSV files behind every number and figure
figures/       light & dark figures and the GIF
tools/         fast_env.sh, data download, figures, kernel checks, eval_sim2real.py, rollout & GIF scripts
tests/         CPU equivalence, reward parity, and compile cache tests
```

</details>

## Acknowledgements

Built on [BlinkMimic](https://github.com/fuyichen0725/blinkmimic), [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack),
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed), SuperMimic (arXiv:2610.28480), InstantMimic
(arXiv:2609.09821), [NablaEngine](https://github.com/sailab-ai/NablaEngine) (Apache-2.0), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp),
[JAX](https://github.com/jax-ml/jax), and LAFAN1 / Unitree G1 (downloaded separately via `tools/download_data.sh`).
Full notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@misc{bohlinger2026xmimicxsoma,
  title  = {XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author = {Bohlinger, Nico and Peters, Jan},
  year   = {2026},
  url    = {https://arxiv.org/pdf/2611.20452}
}
```

## License

Released under the [MIT License](LICENSE). Derived LAFAN1 artifacts (GIF, trained checkpoints) are under CC BY-NC-ND 4.0 (non-commercial use only).
