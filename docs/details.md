# Details of XMimic

The [README](../README.md) has the short version. For BONES-SEED, see [BONES.md](../BONES.md).

## Requirements

Linux x86-64, `git`, `curl`, a C++ compiler and an NVIDIA GPU with driver 580 or newer. For driver 570, install `warp_lang-1.19.0+cu12` from the [Warp releases](https://github.com/NVIDIA/warp/releases). We trained on H100s with 80 GB of memory.

`pip install -r requirements.txt` installs the evaluation, and `source tools/fast_env.sh` installs the training in its own environment and sets `PY_TRAIN`. In a new terminal, activate `.venv` and source `tools/fast_env.sh` again.

## Presets

| Preset | Data | GPUs | Iterations | Complete training |
|---|---|---:|---:|---:|
| `lafan1` | LAFAN1 | 1 | 600 | 26 s |
| `lafan4` | LAFAN1 | 4 | 600 | 11 s |
| `bones1` | BONES-SEED | 1 | 1,150 | 58 s |
| `bones4` | BONES-SEED | 4 | 1,800 | 35 s |

`clock.jsonl` in the folder of a run has the time of every checkpoint since the start of the program. To repeat the evaluation on LAFAN1, run `python -m xmimic.evaluate runs/lafan1 --reps 4`.

## Results

| BONES-SEED, 129,514 motions | GPUs | Training time | Return | Failed motions of each seed |
|---|---:|---:|---:|---:|
| MimicNow | 1 × H100 | 892 s | 0.953 | 0, 0, 0, 1, 0 |
| **XMimic** | 1 × H100 | **58 s** | **0.966** | **0, 0, 0, 0, 0** |
| **XMimic** | 4 × H100 | **35 s** | **0.965** | **0, 0, 0, 0, 0** |

The time and the return are averages over five seeds. We trained MimicNow with its released code. Its paper reports no failed motion, and its released policy also has none in this evaluation. Every policy is evaluated once on each complete motion, without exploration noise, with the unmodified Newton evaluation of [MimicNow](https://github.com/wangyenjen/MimicNow). XMimic is trained in NablaEngine, so the policies are evaluated in a simulator that they have not seen during training. All results are from simulation.

On LAFAN1, XMimic reaches a return of 0.82 without a failed motion in three consecutive evaluations after 16.7 s on one GPU and 9.7 s on four. All times are measured from the start of the program until the checkpoint is saved, with the compiled functions already cached.

## Changes to other packages

XMimic changes the behavior of other packages in four places at runtime, without modifying their files:

- With the one-GPU presets on H100 and H200, `train.py` preloads a small library (`native/xmdev.cpp`) that tells XLA the memory clock and the bus width of an L40S, so that XLA picks other GPU kernels. `XMIMIC_XLA_DESC=none` switches it off.
- It replaces the JAX function that puts the hardware into the name of a stored program, so that machines with the same GPU can share compiled programs. `XMIMIC_CROSS_NODE_CACHE=0` switches it off.
- It changes NablaEngine's CUDA code before it's compiled. The gradient, which XMimic never uses, is always left out. All presets except `lafan4` also make it choose the same points as Newton where a mesh touches the ground. The options `--nabla_hull`, `--nabla_defer`, `--nabla_defs`, `--body_every` and `--newton_contacts` can change more.
- With several GPUs it wraps a class of NVIDIA Warp to count the graphs that Warp records. `XMIMIC_GRAPH_CACHE` and `XMIMIC_RECAPTURE_EVERY` also wrap a function of Warp to limit these graphs, both are off by default. The calculations stay the same.

## Older versions

The versions 1 to 4 are the tags `v1` to `v4`.
